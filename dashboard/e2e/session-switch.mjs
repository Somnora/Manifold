// Does the Workbench show the session that is chosen, and only that one?
//
// Same setup as silent-cloud.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/session-switch.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
//
// The two sessions are made up here, so that one can be slow or fail to load.
// What is written in the box goes to the chosen session: while another
// conversation stands above it, a person answers the wrong one.
import { chromium } from "playwright";
import { visit } from "./support/visit.mjs";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (test) => {
  for (const end = Date.now() + 10000; !(await test()) && Date.now() < end;) await sleep(50);
};

const session = (id, title) => ({
  id, title, status: "paused", model_ref: "local:test", workspace_kind: "local",
  workspace_root: "/w", parent_session_id: null, forked_from_step: null,
  sandbox: "none", tool_mode: "native", tool_names: [], running: false,
  pending_approvals: [], last_error: null,
  checkpoints: [{ id: `cp-${id}`, step_index: 1, kind: "auto", files_changed: [] }],
  turns: [{ step_index: 0, role: "user", content: `This is the talk of ${title}.` }],
});
const views = { a: session("a", "Alpha"), b: session("b", "Beta"), c: session("c", "Gamma") };
const delay = { a: 0, b: 0, c: 0, messages: 0, rollback: 0 };
const broken = new Set();
const asked = [];
const answered = [];
const sentTo = [];
let newest = null;

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
await page.route(/\/harness\/sessions(\/|$|\?)/, async (route) => {
  const [, id, part] = new URL(route.request().url()).pathname
    .match(/\/harness\/sessions(?:\/([^/]+))?(?:\/([^/]+))?/);
  const json = (body, status = 200) => route.fulfill({ status, json: body }).catch(() => {});
  if (!id) {
    const older = Object.values(views).filter((s) => s !== newest);
    const sessions = newest ? [newest, ...older] : older;
    return json({ sessions, total: sessions.length });
  }
  if (part === "events") return route.fulfill({ contentType: "text/event-stream", body: ": ok\n\n" });
  if (part === "swarm") return json({ tree: null });
  if (part) {
    if (part === "messages") {
      sentTo.push(id);
      await sleep(delay.messages);
    }
    if (part === "rollback") {
      await sleep(delay.rollback);
      return json({ performed: true, ok: false, incomplete: true, checkpoint_id: "cp-a",
        restored_files: ["one.py"], errors: [{ path: "two.py", error: "no space left" }],
        safety_checkpoint_id: "cp-before" });
    }
    return json({});
  }
  asked.push(id);
  const wait = delay[id], bad = broken.has(id);
  await sleep(wait);
  answered.push(id);
  return bad ? json({ detail: "the database is locked" }, 500) : json(views[id]);
});

const pane = page.getByTestId("session-pane");
const talk = (title) => page.getByText(`This is the talk of ${title}.`);
const choose = (title) => page.locator("aside button", { hasText: title }).first().click();

await page.goto(`${BASE}/workbench?session=a`, { waitUntil: "domcontentloaded" });
await talk("Alpha").waitFor({ timeout: 30000 });
ok((await page.getByTestId("checkpoint").count()) === 1, "the first session is there");

// 1. The next one takes its time.
delay.b = 1500;
await choose("Beta");
await sleep(400);
ok(!(await talk("Alpha").isVisible()), "the conversation before is gone at once");
ok((await page.locator("textarea").count()) === 0, "nothing can be written before it is there");
ok((await page.getByTestId("checkpoint").count()) === 0, "nor rolled back");
ok((await pane.innerText()).includes("Loading"), "it says that it is loading");
await talk("Beta").waitFor({ timeout: 10000 });
ok(answered.filter((id) => id === "b").length === 1, "it comes as soon as it is loaded, not at the next poll");

// 2. The one before is slow: it neither holds up the next nor comes back.
delay.a = 4000;
await choose("Alpha");
await sleep(200);
await choose("Gamma");
const from = Date.now();
await talk("Gamma").waitFor({ timeout: 10000 });
ok(Date.now() - from < 3500, `the slow one is not waited for (${Date.now() - from} ms)`);
await sleep(4500);
ok((await talk("Gamma").isVisible()) && !(await talk("Alpha").isVisible()),
   "and its late answer changes nothing");

// 3. It cannot be loaded.
delay.a = 0;
broken.add("a");
await choose("Alpha");
await until(async () => (await pane.innerText()).includes("the database is locked"));
ok(!(await talk("Gamma").isVisible()), "after an error the other conversation is not shown");
ok((await pane.innerText()).includes("the database is locked"), "the error is");
broken.clear();
await talk("Alpha").waitFor({ timeout: 10000 });
ok(true, "it is asked for again");

// 4. A session that was loaded stays on screen when one poll fails.
broken.add("a");
const before = asked.length;
while (asked.length < before + 2) await sleep(100);
ok(await talk("Alpha").isVisible(), "a failed poll does not empty the page");

// 5. Nobody chose a session, so the newest one is shown. While somebody
// writes to it, an agent starts a newer one.
broken.clear();
await page.goto(`${BASE}/workbench`, { waitUntil: "domcontentloaded" });
await talk("Alpha").waitFor({ timeout: 30000 });
await page.locator("textarea").fill("Go on");
newest = session("n", "Newest");
views.n = newest;
delay.n = 0;
await page.locator("aside button", { hasText: "Newest" }).waitFor({ timeout: 10000 });
await sleep(500);
ok(await talk("Alpha").isVisible(), "a new session does not take the place of the one written to");
await page.locator("textarea").press("Enter");
await until(() => sentTo.length);
ok(sentTo.join() === "a", `the message goes to it (${sentTo.join()})`);
await page.getByRole("button", { name: "Send", exact: true }).waitFor({ timeout: 10000 });

// 6. Somebody writes on while a message is on its way. All of it went when the
// answer came (Phase 460).
delay.messages = 1200;
const box = page.locator("textarea");
await box.fill("Run the tests");
await box.press("Enter");
await box.pressSequentially(" and fix what fails");
await page.getByRole("button", { name: "Send", exact: true }).waitFor({ timeout: 10000 });
ok(await box.inputValue() === "and fix what fails",
   `what was written meanwhile stays (${await box.inputValue()})`);
await box.press("Enter");
await page.getByRole("button", { name: "Send", exact: true }).waitFor({ timeout: 10000 });
ok(await box.inputValue() === "" && sentTo.length === 3, "and what was sent goes");

// 6b. A message that was begun stays with its session (Phase 512).
await box.fill("Only for Alpha");
await choose("Beta");
await talk("Beta").waitFor({ timeout: 10000 });
ok(await box.inputValue() === "", "it does not stand in the box of the next one");
await choose("Alpha");
await talk("Alpha").waitFor({ timeout: 10000 });
ok(await box.inputValue() === "Only for Alpha", "and is there again with its own");
await box.press("Enter");
await choose("Beta");
await talk("Beta").waitFor({ timeout: 10000 });
await box.fill("Only for Beta");
await sleep(1500);
ok(await box.inputValue() === "Only for Beta" && sentTo.at(-1) === "a",
   "what is on its way to one session takes nothing from another");
await box.fill("");

// 6c. Files that could not be put back. The page said "Rolled back" whatever the answer
// was (Phase 513), and said it in whichever session was open by then.
await choose("Alpha");
await talk("Alpha").waitFor({ timeout: 10000 });
delay.rollback = 1500;
await page.getByTestId("checkpoint").getByRole("button", { name: "Go back" }).click();
await choose("Gamma");
await talk("Gamma").waitFor({ timeout: 10000 });
await sleep(2000);
const partly = page.getByText("Only a part went back to cp-a.");
ok(await partly.count() === 0, "what became of one session's files is not said about another");
await choose("Alpha");
await partly.waitFor({ timeout: 10000 });
const told = await partly.innerText();
ok(told.includes("Put back: one.py.") && told.includes("Failed: two.py: no space left") &&
   told.includes("To take this back, go back to cp-before."),
   "it says which files went back and which did not");

// 7. A link to another session, on the Workbench itself. The page read its
// address once, as it opened, and such a link did nothing (Phase 485).
const at = new Date().toISOString();
await page.route(/\/approvals\/pending$/, (route) => route.fulfill({ json: { timeout_seconds: 600, approvals: [{
  id: "card", run_id: "harness:c", run_goal: "Gamma", seq: 1, status: "pending", action: "shell_mutating",
  created_at: at, args: { tool: "run_shell", expires_at: at, preview: { command: "make", sandbox: "host" } } }] } }));
await page.getByText("Something in another run or session waits for your approval.").waitFor({ timeout: 15000 });
await page.getByTestId("global-approvals-chip").click();
await page.getByRole("dialog").getByRole("link", { name: "Gamma" }).click();
await talk("Gamma").waitFor({ timeout: 10000 });
ok(await page.getByRole("dialog").count() === 0, "a card's link opens its session, and the list closes");
ok((await pane.innerText()).includes("This waits for your approval."), "where the card waits as well");
await page.reload({ waitUntil: "domcontentloaded" });
await talk("Gamma").waitFor({ timeout: 30000 });
ok(true, "the session that was open is open after a reload");

// 8. The same with what the command palette offers, and more than once.
const pick = async (entry) => {
  await page.keyboard.press("ControlOrMeta+k");
  const looked = page.getByRole("dialog").getByRole("textbox");
  await looked.fill(entry);
  await looked.press("Enter");
};
for (const [where, entry, title] of [
  ["/workbench", "New agent session", "#new-session-title"],
  ["/models", "Deploy Any Model", "#deploy-wizard-title"]]) {
  await visit(page, `${BASE}${where}`, "/approvals/pending");
  let opened = 0;
  for (let i = 0; i < 2; i++) {
    await pick(entry);
    opened += await page.locator(title).waitFor({ timeout: 5000 }).then(() => 1, () => 0);
    await page.keyboard.press("Escape");
    await page.locator(title).waitFor({ state: "detached", timeout: 5000 });
  }
  ok(opened === 2, `"${entry}" works on ${where} itself, twice (${opened})`);
}

// 9. The model ran on this computer, and ended with Manifold (Phase 583). The session
// said only that it had failed, and the page had no way to go on.
const NAME = "org/small-GGUF:Q4_K_M", REF = `local:llamacpp-lr_dfbdb3d0/${NAME}`;
const its = { id: "lr_dfbdb3d0", engine: "llamacpp", model: NAME, served_model: NAME, brain_ref: REF,
  base_url: "http://127.0.0.1:18100/v1", context_length: 16384, status: "stopped", reason: null, log_tail: [] };
let brains = [], started = null, resumed = 0;
await page.route(/\/brains$/, (route) => route.fulfill({ json: { brains } }));
await page.route(/\/local-runners$/, (route) => route.fulfill({ json: { engines: {}, runners: [its] } }));
await page.route(/\/local-runners\/start$/, (route) => {
  started = route.request().postDataJSON();
  brains = [{ ref: REF, kind: "local", label: NAME, model: NAME, detail: "", ready: false }];
  return route.fulfill({ status: 201, json: { runner: { ...its, status: "running" } } });
});
await page.route(/\/harness\/sessions\/a\/resume$/, (route) => { resumed += 1; return route.fulfill({ json: {} }); });
// Kept from before Phase 583, with the number that it had then.
Object.assign(views.a, { status: "failed", last_error: `${NAME} is not running.`,
  model_ref: `local:llamacpp-lr_00000000/${NAME}` });
await page.goto(`${BASE}/workbench?session=b`, { waitUntil: "domcontentloaded" });
await talk("Beta").waitFor({ timeout: 30000 });
const away = page.getByTestId("start-its-model");
await sleep(1000);
ok(await away.count() === 0, "a session on another kind of model is not told to start one");
await choose("Alpha");
await away.waitFor({ timeout: 10000 });
const shown = await page.getByTestId("session-pane").innerText();
ok(shown.includes(`${NAME} on this computer`) && !shown.includes("lr_0000"),
   "a session names its model in words, not by the reference that requests use");
ok((await away.innerText()).includes(`${NAME}, is not running on this computer.`), "it says which model is away");
await away.getByRole("button", { name: "Start it and go on" }).click();
const form = page.getByRole("dialog");
ok(await form.getByLabel(/^Model/).inputValue() === NAME
   && await form.getByLabel(/^Text it can read/).inputValue() === "16384", "with what it was started with before");
await form.getByRole("button", { name: "Start model" }).click();
await away.waitFor({ state: "detached", timeout: 10000 });
ok(started?.model === NAME && started.ctx_size === 16384 && resumed === 1,
   `the model is started and the session goes on (${started?.model}, ${resumed})`);

// 10. Any other model that is gone, on a machine that was ended (Phase 584): the session
// was bound to it, so its conversation was lost for work.
brains = [{ ref: REF, kind: "local", label: NAME, model: NAME, detail: "", ready: true }];
const wanted = [];
await page.route(/\/harness\/sessions\/b\/(model|resume)$/, (route) => {
  const what = route.request().url().split("/").at(-1);
  wanted.push([what, route.request().postDataJSON()?.model]);
  if (what === "resume") return route.fulfill({ json: {} });
  if (wanted.length === 1)
    return route.fulfill({ status: 409, json: { detail: `model "${wanted[0][1]}" is not available: no route` } });
  const before = views.b.model_ref;
  views.b.model_ref = wanted.at(-1)[1];
  return route.fulfill({ json: { model_ref: views.b.model_ref, previous_model_ref: before } });
});
Object.assign(views.b, { status: "failed", last_error: "no model named org/large", model_ref: "org/large" });
Object.assign(views.a, { parent_session_id: "b", forked_from_step: null });
const change = page.getByRole("button", { name: "Change model", exact: true });
await page.goto(`${BASE}/workbench?session=a`, { waitUntil: "domcontentloaded" });
await talk("Alpha").waitFor({ timeout: 30000 });
ok(await change.count() === 0, "a helper keeps the model that its session chose");
await choose("Beta");
await change.click();
const other = page.getByRole("dialog");
ok((await other.innerText()).includes("It has org/large now."), "it says which model the session has");
await other.getByRole("button", { name: NAME }).click();
ok(await other.getByLabel(/^Model/).inputValue() === REF, "what runs now can be chosen");
await other.getByRole("button", { name: "Use it and go on" }).click();
await other.getByText("is not available: no route").waitFor({ timeout: 10000 });
ok(await other.getByLabel(/^Model/).inputValue() === REF, "a refusal is said, and the choice stays");
await other.getByRole("button", { name: "Use it and go on" }).click();
await other.waitFor({ state: "detached", timeout: 10000 });
await until(() => wanted.length === 3);
ok(JSON.stringify(wanted) === JSON.stringify([["model", REF], ["model", REF], ["resume", undefined]]),
   `the session has it, and goes on (${wanted.map(([what]) => what)})`);

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall passed");
process.exit(fail.length ? 1 : 0);
