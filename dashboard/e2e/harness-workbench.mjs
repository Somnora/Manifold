// End-to-end browser verification for the Phase 124 Manifold Harness Workbench UI.
//
// Run against the STATIC EXPORT + a mock backend (zero live spend):
//   MANIFOLD_MOCK=1 uv run --directory ../backend uvicorn app.main:create_default_app --factory --port 8123
//   NEXT_PUBLIC_API_URL=http://127.0.0.1:8123 npm run build
//   python3 e2e/serve-export.py 3123
//   BASE=http://127.0.0.1:3123 npx --yes playwright node e2e/harness-workbench.mjs
//
// Checks:
//   1. Zero uncaught page errors or hydration mismatches across /, /autopilot,
//      /models, /workbench, /history, and /settings.
//   2. GlobalApprovalBanner chip is present in the header and opens a
//      portal-mounted drawer on <body> that closes with Escape. The Autopilot
//      page draws the same cards, and neither says "none" when it cannot know.
//   3. /models Model Hub loads live models, opens Deploy Any Model (portalled),
//      compiles a real serving plan via POST /models/plan, and opens Connect
//      Any Agent with zero leaked secrets via GET /gateway/client-config.
//   4. /workbench 3-Pane Agent Workbench renders cleanly, opens + New Session,
//      and switches to Shootouts & Capsules.
//   5. /history Worklog tab and /settings Shadeform + Names for models +
//      External MCP Servers cards render and hydrate cleanly from the backend.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:3123").replace(/\/+$/, "");
const fail = [];
const pageErrors = [];

const ok = (cond, msg, seen = "") => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}${cond || !seen ? "" : `\n      ${seen}`}`);
  if (!cond) fail.push(msg);
};

const browser = await (async () => {
  try {
    return await chromium.launch(
      process.env.CHROME_BIN ? { executablePath: process.env.CHROME_BIN } : {},
    );
  } catch {
    return await chromium.launch({ channel: "chrome" });
  }
})();
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
page.on("pageerror", (e) => {
  console.log("  [pageerror]", e.message);
  pageErrors.push(e.message);
});
page.on("console", (msg) => {
  if (msg.type() === "error" && /hydration/i.test(msg.text())) {
    console.log("  [hydration error]", msg.text());
    pageErrors.push(msg.text());
  }
});

// 1. Home + GlobalApprovalBanner portal check
await page.goto(`${BASE}/`, { waitUntil: "networkidle" });
const approvalChip = page.locator('[data-testid="global-approvals-chip"]');
await approvalChip.waitFor({ state: "visible", timeout: 15000 });
ok(await approvalChip.isVisible(), "GlobalApprovalBanner chip is visible on /");

await approvalChip.click();
const approvalTitle = page.locator("#global-approvals-title");
await approvalTitle.waitFor({ state: "visible", timeout: 10000 });
const approvalPortalled = await page.evaluate(() => {
  const el = document.getElementById("global-approvals-title");
  if (!el) return false;
  let cur = el;
  while (cur.parentElement && cur.parentElement !== document.body) {
    cur = cur.parentElement;
  }
  return cur.parentElement === document.body && cur.getAttribute("role") === "dialog";
});
ok(approvalPortalled, "GlobalApprovalBanner drawer is portalled to <body>");
await page.keyboard.press("Escape");
await approvalTitle.waitFor({ state: "detached", timeout: 5000 });
ok(true, "GlobalApprovalBanner drawer closes on Escape");

// 1b. Command palette (⌘K) opens portalled to <body> and closes on Escape
await page.getByRole("button", { name: /Open command palette/i }).click();
const paletteTitle = page.locator("#command-palette-title");
await paletteTitle.waitFor({ state: "visible", timeout: 10000 });
await page.keyboard.press("Escape");
await paletteTitle.waitFor({ state: "detached", timeout: 5000 });
ok(true, "Command palette opens portalled and closes on Escape");

// 1c. Approvals on /autopilot. The answers are stubbed, because mock mode has
// no agent card to show and no way to fail or refuse on demand.
const approvals = page.locator('[data-testid="autopilot-approvals"]');
const says = (locator, text) =>
  locator.filter({ hasText: text }).waitFor({ timeout: 15000 }).then(() => true, () => false);
const shot = async (name) => {
  if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/${name}.png` });
};
const now = Date.now();
const agentCard = {
  id: "card-agent", run_id: "harness:s1", run_goal: null, seq: 1, status: "pending",
  action: "harness_shell", created_at: new Date(now).toISOString(),
  args: {
    tool: "run_shell", call_id: "c1", expires_at: new Date(now + 170_000).toISOString(),
    preview: { files_changed_by_session: ["a.js", "b, c.js"],
               command: "npm test -- --runInBand", cwd: "/work/demo", sandbox: "host", risk: "mutating",
               note: "Runs directly on the computer that Manifold runs on." },
  },
};
const autopilotCard = {
  id: "card-autopilot", run_id: "run-1", run_goal: "train the student", seq: 2, status: "pending",
  action: "launch_gpu", created_at: new Date(now).toISOString(),
  args: { instance_type: "gpu_1x_a10", region: "us-west-1", provider: "lambda",
          hourly_rate_usd: 1.29 },
};
const unpricedCard = {
  ...autopilotCard, id: "card-unpriced",
  args: { instance_type: "gpu_1x_a10", region: "us-west-1", provider: "lambda" },
};
const jobCard = {
  ...autopilotCard, id: "card-job", action: "run_job",
  args: { template: "gpu-smoke", auto_manage: true, provider: "lambda", hourly_rate_usd: 0.75 },
};
const wakeCard = {
  ...autopilotCard, id: "card-wake", run_id: "autowake:coder", run_goal: null,
  args: { alias: "coder", idle_timeout_seconds: 900, model_id: "Qwen/Qwen3-8B", instance_type: "gpu_1x_a100", hourly_rate_usd: 1.99 },
};
const reply = (status, json) =>
  ({ status, json, headers: { "access-control-allow-origin": "*" } });
const failing = reply(500, { detail: "stubbed failure" });
const listing = (...cards) => reply(200, { approvals: cards, timeout_seconds: 600 });
let answer = failing;
const decided = [];
await page.route(/\/approvals\/[^/]+$/, (route) => {
  const request = route.request();
  if (request.method() !== "POST") return route.fulfill(answer);
  decided.push([new URL(request.url()).pathname, request.postDataJSON()]);
  return route.fulfill(reply(403, { detail: "deciding this needs admin" }));
});

await page.goto(`${BASE}/autopilot`, { waitUntil: "networkidle" });
ok(await says(approvals, "cannot be shown yet"), "/autopilot says approvals could not be loaded");
ok((await approvalChip.innerText()).includes("—"), "the header shows no count it does not have");
await shot("approvals-1-not-loaded");

answer = listing(agentCard, autopilotCard, unpricedCard, jobCard, wakeCard);
ok(await says(approvals, "Waiting for your approval (5)"), "/autopilot lists what is waiting");
const cards = await approvals.innerText();
ok(cards.includes("$ npm test -- --runInBand"), "an agent's card shows its command");
ok(!/[{}]|harness|run_shell|launch_gpu|cwd|sandbox:|mutating|card-|run-1/.test(cards),
   "no card shows raw JSON or a name from the code", cards);
ok(/Run a command on this computer\s+An agent asks\./.test(cards) &&
   /Launch a GPU machine 1x A10 \(24 GB PCIe\)\s+Autopilot asks\. train the student/.test(cards),
   "each says in words who wants to do what", cards);
ok(/In the folder:\s*\/work\/demo/.test(cards) && /Region:\s*California, USA \(us-west-1\)/.test(cards) &&
   /Cloud:\s*Lambda/.test(cards) && cards.includes("Runs directly on the computer that Manifold runs on."),
   "with where it happens", cards);
ok(/Start the job gpu-smoke\s+Autopilot asks/.test(cards) && cards.includes("$0.75 per hour"),
   "a job that gets a machine of its own has its price too", cards);
ok(/changed:\s*a\.js, "b, c\.js"/.test(cards) && /unused for:\s*15m/.test(cards),
   "files and times are not written as in the code", cards);
ok(cards.includes("A request to the model name coder asks.") && cards.includes("$1.99 per hour"),
   "a name that starts a machine is not called Autopilot", cards);
ok(cards.includes("$1.29 per hour"), "a card that rents a GPU names its price");
ok(cards.includes("not known: the cloud's price list"), "and says when nobody can tell it");
ok(/auto-denies in 2m/.test(cards), "an agent's card counts down to its own deadline");
ok(/auto-denies in (9|10)m/.test(cards), "an Autopilot card counts down on Autopilot's clock");
await shot("approvals-2-waiting");

await approvals.getByRole("button", { name: "Deny" }).first().click();
ok(await says(approvals, "STILL PENDING"), "a refused decision says the action is still pending");
ok(
  JSON.stringify(decided) === JSON.stringify([["/approvals/card-agent", { approve: false }]]),
  `the click decided that card and nothing else (sent ${JSON.stringify(decided)})`,
);

answer = failing;
ok(await says(approvals, "NOT live"), "cards from before a failed poll are marked as not live");
ok(
  await approvals.getByRole("button", { name: "Approve" }).first().isDisabled(),
  "and cannot be decided until the backend answers",
);
await shot("approvals-3-not-live");

answer = listing();
await approvals.waitFor({ state: "detached", timeout: 15000 });
ok((await approvalChip.innerText()).includes("0"), "nothing waiting: no panel, and a count of 0");
answer = failing;
ok(await says(approvals, "Nothing was waiting then"), "after a failed poll, none is only what was true then");
await approvalChip.click();
await approvalTitle.waitFor({ timeout: 10000 });
ok(
  (await approvalTitle.innerText()).includes("—") &&
    !(await page.locator('[role="dialog"]').innerText()).includes("Nothing is waiting for you"),
  "the header's list does not say none are pending either",
);
await shot("approvals-4-unknown");
await page.keyboard.press("Escape");
await approvalTitle.waitFor({ state: "detached", timeout: 5000 });
await page.unroute(/\/approvals\/[^/]+$/);

// 2. Model Hub (/models): Deploy Any Model + Connect Any Agent + Tabs
await page.goto(`${BASE}/models`, { waitUntil: "networkidle" });
await page.getByRole("heading", { name: "Models", exact: true }).waitFor({ timeout: 15000 });
ok(true, "/models has its heading");

// A signed-in program and a paid API cannot be asked through /v1. Their
// Workbench, Connect and Terminal all ended in a refusal, and for somebody who
// has codex or claude and no model yet that was the only row.
const brains = [
  { ref: "cli:codex", kind: "cli", label: "codex CLI", model: "codex", ready: true, location: "frontier_api" },
  { ref: "api:test", kind: "api", label: "Test API", model: "test-1", ready: true, location: "frontier_api" },
];
const onlyThese = (route) => route.fulfill({ json: { brains } });
await page.route(`${BASE}/brains`, onlyThese);
await page.goto(`${BASE}/models`, { waitUntil: "networkidle" });
const actions = async (name) =>
  page.getByRole("row", { name }).locator("a, button").allInnerTexts();
await page.getByRole("row", { name: /cli:codex/ }).waitFor();
ok(String(await actions(/cli:codex/)) === "Autopilot" && String(await actions(/api:test/)) === "Autopilot",
   `what cannot serve requests is offered for Autopilot alone (${await actions(/cli:codex/)})`);
ok(await page.getByText("No models serving yet").waitFor({ timeout: 8000 }).then(() => true, () => false),
   "and is no model being served");
brains.unshift({ ref: "instance:i-1", kind: "instance", label: "Served", model: "org/served", ready: true, location: "cloud_gpu",
  detail: "on trainer, port 8080" });
await page.getByRole("button", { name: "Refresh" }).first().click();
await page.getByRole("row", { name: /org\/served/ }).waitFor();
ok(String(await actions(/org\/served/)).startsWith("Chat,Workbench,Connect,Terminal") &&
   await page.getByText("No models serving yet").count() === 0, "a served model has them all");
const servedRow = await page.getByRole("row", { name: /org\/served/ }).innerText();
ok(servedRow.includes("on trainer, port 8080") && servedRow.includes("GPU machine") && !servedRow.includes("i-1"),
   `it names its machine, not the machine's id (${servedRow.replace(/\s+/g, " ")})`);
// Its chat is the one of its machine, with tools. A second model there has its own (Phase 673).
brains.unshift({ ...brains[0], ref: "instance:i-1:8081", model: "org/second" });
const askedFor = [];
await page.route(`${BASE}/instances/i-1/model*`, (route) => {
  const port = new URL(route.request().url()).searchParams.get("port");
  askedFor.push(port);
  return route.fulfill({ json: { serving: true, ready: true, endpoints: [], port: Number(port ?? 8080),
    model_id: port === "8081" ? "org/second" : "org/served" } });
});
await page.getByRole("button", { name: "Refresh" }).first().click();
for (const [name, port] of [["org/served", null], ["org/second", "8081"]]) {
  await page.getByRole("row", { name: new RegExp(name) })
    .getByRole("button", { name: "Chat", exact: true }).click();
  ok(await page.getByText(`Chatting with ${name} on this machine`).waitFor({ timeout: 8000 })
       .then(() => true, () => false) && askedFor.at(-1) === port
     && await page.getByRole("checkbox", { name: "Tools" }).filter({ visible: true }).count() === 1,
     `the chat with ${name} is the one on its machine`);
}
for (let n = 0; n < 2; n++) await page.getByTitle("Close this panel").first().click();
brains.shift();
await page.unroute(`${BASE}/instances/i-1/model*`);
ok(/your own login/.test(await page.getByRole("row", { name: /cli:codex/ }).innerText()) &&
   /a company's API/.test(await page.getByRole("row", { name: /api:test/ }).innerText()),
   "and the others say where they run in plain words");
const columns = async () => (await page.getByRole("columnheader").allInnerTexts()).join().toLowerCase();
ok(await columns() === "model,runs on,status,actions",
   `a column that no model has a value for is left out (${await columns()})`);
brains[0].hourly_cost_usd = 1.29;
await page.getByRole("button", { name: "Refresh" }).first().click();
await page.getByRole("columnheader", { name: "$/hr" }).waitFor();
ok(/\$1\.29/.test(await page.getByRole("row", { name: /org\/served/ }).innerText()) &&
   /—/.test(await page.getByRole("row", { name: /cli:codex/ }).innerText()),
   "one that a model has a value for is there, with a dash for the others");

// The dialog of a served model could load an adapter, and showed neither that
// it was there nor a way to take it out again.
const machine = { endpoints: [], servers: [
  { port: 8080, model: "org/served", ready: true, loras: ["old-lora"], takes_loras: true },
  { port: 8081, model: "org/second", ready: true, loras: [], takes_loras: true },
  { port: 8082, model: "org/fixed", ready: true, loras: [], takes_loras: false },
  { port: 8083, model: "org/loading", ready: false, loras: null, takes_loras: true },
] };
const loraCalls = [];
await page.route(`${BASE}/instances/i-1/**`, (route) => {
  const [what] = route.request().url().split("/").slice(-1);
  if (route.request().method() === "GET") return route.fulfill({ json: machine });
  const sent = route.request().postDataJSON();
  loraCalls.push([what, sent]);
  const server = machine.servers.find((s) => s.port === sent.port);
  server.loras = what === "load" ? [...server.loras, sent.lora_name]
    : server.loras.filter((name) => name !== sent.lora_name);
  return route.fulfill({ json: {} });
});
await page.getByRole("row", { name: /org\/served/ }).getByRole("button", { name: "LoRAs / Endpoints" }).click();
const serversDialog = page.getByRole("dialog");
await serversDialog.getByText("old-lora").waitFor();
ok(await serversDialog.getByText("It takes no adapters while it runs.").count() === 1 &&
   await serversDialog.getByText("It is not answering yet.").count() === 1 &&
   await serversDialog.getByText("No adapter is loaded.").count() === 1,
   "the dialog says of every server what it has, or that it takes none");
const which = serversDialog.getByLabel("Server");
ok(String(await which.locator("option").evaluateAll((o) => o.map((x) => x.value))) === "8080,8081",
   "an adapter can go to those that take one");
await which.selectOption("8081");
// The chosen server stopped answering, and the adapter went to the first one.
machine.servers[1].ready = false;
await which.locator('option[value="8081"]', { hasText: "does not answer now" }).waitFor({ state: "attached", timeout: 9000 });
ok(await which.inputValue() === "8081"
   && await serversDialog.getByRole("button", { name: "Load adapter" }).isDisabled(),
   "a server that was chosen stays chosen while it does not answer");
machine.servers[1].ready = true;
await serversDialog.getByLabel("Name of the adapter").fill("new-lora");
await serversDialog.getByLabel("Path of the adapter").fill("/data/outputs/new-lora");
await serversDialog.getByRole("button", { name: "Load adapter" }).click();
await serversDialog.getByText("new-lora", { exact: true }).waitFor();
ok(JSON.stringify(loraCalls) === JSON.stringify([["load",
     { lora_name: "new-lora", lora_path: "/data/outputs/new-lora", port: 8081 }]]),
   `it is loaded where it was meant to be, and shown (${JSON.stringify(loraCalls)})`);
await serversDialog.getByRole("button", { name: "Unload" }).first().click();
await serversDialog.getByText("old-lora", { exact: true }).waitFor({ state: "detached" });
ok(loraCalls[1]?.[0] === "unload" && loraCalls[1][1].port === 8080, "and it can be unloaded");
machine.servers = null;
await serversDialog.getByText("There is no connection to this machine").waitFor({ timeout: 8000 });
ok(true, "without a connection it does not say that there is none");
await page.keyboard.press("Escape");
await serversDialog.waitFor({ state: "detached" });
await page.unroute(`${BASE}/instances/i-1/**`);

await page.getByRole("row", { name: /cli:codex/ }).getByRole("link", { name: "Autopilot" }).click();
const brain = page.locator('select:has(option[value="cli:codex"])');
await brain.waitFor();
await page.waitForFunction(() => document.querySelector("select")?.value === "cli:codex", undefined,
  { timeout: 5000 }).catch(() => {});
ok(await brain.inputValue() === "cli:codex", "and Autopilot opens with the one that was chosen");
// It stops being there. The first of the others took its place without a word (Phase 515).
await page.getByPlaceholder(/^e\.g\. "Run the gpu-smoke job/).fill("Look at the machine");
const startRun = page.getByRole("button", { name: "Start run" });
const enabled = await startRun.isEnabled();
const codex = brains.splice(brains.findIndex((b) => b.ref === "cli:codex"), 1);
brains.push({ ref: "local:mlx-lr_1/small", kind: "local", label: "small (mlx, managed local)", model: "small", ready: false,
  location: "local_machine", detail: "" });
await page.getByText("is not available now. Choose another model").waitFor({ timeout: 15000 });
ok(await brain.locator('option[value="local:mlx-lr_1/small"]').textContent() === "small (mlx, managed local) · still loading",
   "a model that still loads is listed as such");
brains.pop();
ok(enabled && await brain.inputValue() === "cli:codex" && await startRun.isDisabled(),
   "a model that is gone is named, and no other one is started instead");
await brain.selectOption({ index: 1 });
ok(await startRun.isEnabled(), "another one can be chosen");
brains.push(...codex);
await page.unroute(`${BASE}/brains`, onlyThese);
await page.goto(`${BASE}/models`, { waitUntil: "networkidle" });

// Deploy Any Model wizard -> live POST /models/plan
await page.getByRole("button", { name: /Deploy Any Model/i }).click();
const deployHeading = page.getByRole("heading", { name: /Deploy Any Model/i });
await deployHeading.waitFor({ state: "visible", timeout: 10000 });
await page.getByRole("button", { name: "Find machines that fit" }).click();
const planBox = page.locator('[data-testid="serving-plan-preview"]');
await planBox.waitFor({ state: "visible", timeout: 20000 });
const planText = await planBox.innerText();
ok(
  planText.trim().length > 10 && /run by (vLLM|SGLang|llama\.cpp)/.test(planText) && !/undefined/.test(planText),
  "Deploy Any Model compiled and rendered live serving plan via POST /models/plan",
);
await page.keyboard.press("Escape");
await deployHeading.waitFor({ state: "detached", timeout: 5000 });

// Connect Any Agent modal -> live GET /gateway/client-config
await page.getByRole("button", { name: /Connect Any Agent/i }).click();
const connectHeading = page.locator("#connect-agent-title");
await connectHeading.waitFor({ state: "visible", timeout: 10000 });
await page.waitForFunction(
  () => {
    const dlg = document.querySelector('[role="dialog"]');
    return dlg && /ANTHROPIC_BASE_URL|OPENAI_BASE_URL|127\.0\.0\.1/i.test(dlg.textContent || "");
  },
  undefined,
  { timeout: 10000 },
);
const connectText = await page.locator('[role="dialog"]').innerText();
ok(
  /ANTHROPIC_BASE_URL|127\.0\.0\.1/i.test(connectText),
  "Connect Any Agent loaded live Claude Code snippet from /gateway/client-config",
);
ok(
  !/sk-ant-api03|sk-proj-/i.test(connectText),
  "Connect Any Agent leaks zero raw API secrets",
);
// "uv run manifold-agent" was shown in the packaged app too, which has no uv.
const { agent_command } = await (await fetch(`${BASE}/settings/status`)).json();
await page.getByRole("button", { name: "manifold-agent CLI" }).click();
await page.getByLabel("Model (optional)").fill("org/model");
ok(
  await page.getByText(`${agent_command} --model "org/model"`, { exact: true })
    .waitFor({ timeout: 5000 }).then(() => true, () => false),
  "the terminal agent is started as this install starts it",
);
// Whose command it is. The one before stayed until the next came, or for good (Phase 514).
const oneCommand = (url) => url.pathname === "/gateway/client-config";
await page.route(oneCommand, async (route) => {
  if (new URL(route.request().url()).searchParams.get("client") !== "aider") return route.continue();
  return route.fulfill({ status: 500, json: { detail: "no answer for aider" } });
});
const connect = page.getByRole("dialog");
await connect.getByRole("button", { name: "Claude Code", exact: true }).click();
await connect.getByText("ANTHROPIC_BASE_URL").first().waitFor({ timeout: 10000 });
await connect.getByRole("button", { name: "Aider", exact: true }).click();
await connect.getByText("no answer for aider").waitFor({ timeout: 10000 });
ok(await connect.getByText("ANTHROPIC_BASE_URL").count() === 0,
   "the command of one program does not stand under another");
await page.unroute(oneCommand);
await page.keyboard.press("Escape");
await connectHeading.waitFor({ state: "detached", timeout: 5000 });

// Shootouts & Capsules tab on /models
await page.getByRole("button", { name: "Comparisons & run records" }).click();
await page.getByRole("button", { name: /^Comparisons \(/ }).waitFor({ timeout: 10000 });
await page.route(`${BASE}/brains`, onlyThese);
await page.getByRole("button", { name: "+ Compare models" }).click();
await page.locator("#new-shootout-title").waitFor({ state: "visible", timeout: 10000 });
// Its two models had to be typed from memory.
const model = (which) => page.getByLabel(`Model ${which}`, { exact: true });
await page.locator("#shootout-models option").first().waitFor({ state: "attached" });
ok(String(await page.locator("#shootout-models option").evaluateAll((o) => o.map((x) => x.value))) === "org/served" &&
   await model("A").inputValue() === "org/served" && await model("B").inputValue() === "",
   "a comparison proposes the models that run, and no program or paid model");
await model("A").fill("coder");
ok(await model("A").inputValue() === "coder" && await page.getByLabel("Folder on this computer").count() === 1,
   "another can be typed, and the folder is picked as for a session");
// The browser itself refused $0.25: it took steps of ten cents only.
const takes = (field, amount) => field.fill(amount).then(() =>
  field.evaluate((input) => input.checkValidity()));
ok(await takes(page.getByLabel(/Stop at this cost/), "0.25") &&
   !await takes(page.getByLabel(/Stop at this cost/), "-1"),
   "a comparison can be stopped at any amount");
await page.keyboard.press("Escape");
await page.locator("#new-shootout-title").waitFor({ state: "detached", timeout: 5000 });
await page.unroute(`${BASE}/brains`, onlyThese);
await page.getByRole("button", { name: /^Run records \(/ }).click();
ok(true, "/models: comparisons, run records and the form for a new comparison open");

// 3. Agent Workbench (/workbench)
await page.goto(`${BASE}/workbench`, { waitUntil: "networkidle" });
await page.getByRole("heading", { name: /Agent Workbench/i }).waitFor({ timeout: 15000 });
ok(true, "/workbench 3-pane cockpit heading renders");
ok(!(await page.locator("main").innerText()).includes("Loading"),
   "with no session open, nothing is said to be loading");

await page.getByTestId("new-workbench-session-btn").click();
const newSessionHeading = page.locator("#new-session-title");
await newSessionHeading.waitFor({ state: "visible", timeout: 10000 });
ok(true, "+ New Session modal opens portalled on /workbench");
await page.getByText("More options", { exact: true }).click();
ok(await takes(page.getByLabel(/GPU limit in USD/), "1.25") &&
   !await takes(page.getByLabel(/GPU limit in USD/), "-1"),
   "a session's GPU limit can be any amount");
ok(await takes(page.getByLabel(/Token limit/), "200000") &&
   !await takes(page.getByLabel(/Token limit/), "0"),
   "and it can have a token limit, which bounds what a paid API bills");
await page.keyboard.press("Escape");
await newSessionHeading.waitFor({ state: "detached", timeout: 5000 });

// 3b. Somebody new: no session, no model, no machine. Then a machine.
{
  const fresh = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  let machines = [];
  const says = (path, json) =>
    fresh.route(`${BASE}${path}`, (route) => route.fulfill({ json: json() }));
  await says("/brains", () => ({ brains: [] }));
  await says("/gateway/aliases", () => ({ aliases: {}, answering: [] }));
  await fresh.route(`${BASE}/harness/sessions*`, (route) =>
    route.fulfill({ json: { sessions: [], total: 0 } }));
  await says("/instances", () => ({
    instances: machines, clouds_not_answering: [], turned_off: [] }));
  // The last session worked in a folder of this computer.
  await fresh.addInitScript(() => localStorage.setItem("manifold-workbench-last-session",
    JSON.stringify({ workspaceKind: "local", workspaceRoot: "/Users/me/code" })));
  await fresh.goto(`${BASE}/workbench`, { waitUntil: "networkidle" });
  const pane = fresh.getByTestId("session-pane");
  await pane.getByText("An agent needs a model, and none is running yet.").waitFor();
  const ways = await pane.getByRole("link").evaluateAll((all) =>
    all.map((a) => a.getAttribute("href").replace("/?", "?").replace("/#", "#")));
  ok(ways.join(" ") === "/models?action=runner /models?action=deploy " +
     "/settings?tab=models#model-servers /settings?tab=models#model-keys",
     "without a model the Workbench says how to get one, the free way first");
  ok(await fresh.getByRole("button", { name: "Details" }).count() === 0 &&
     await fresh.getByText(/^Go back/).count() === 0,
     "and shows no empty panel about a session that is not there");
  await fresh.getByTestId("new-workbench-session-btn").click();
  const form = fresh.getByRole("dialog");
  await form.getByLabel("Where it works").selectOption("remote_gpu");
  await form.getByText("No GPU machine is running.").waitFor();
  ok(await form.getByRole("button", { name: "Start session" }).isDisabled(),
     "a session on a machine waits for a machine");
  const box = (id, connection_state) => ({ id, name: id, connection_state, region: "r1",
    instance_type: "gpu_1x_a10", gpu_description: "A10" });
  machines = [box("starts", "connecting")];
  await form.getByText("No GPU machine is connected yet.").waitFor({ timeout: 20000 });
  machines = [box("starts", "connecting"), box("first", "connected"), box("second", "connected")];
  const there = form.getByLabel("Folder there (optional)");
  await there.waitFor({ timeout: 20000 });
  ok(await there.inputValue() === "" &&
     (await there.getAttribute("placeholder")) === "/workspace/ephemeral",
     "a folder of this computer is not proposed on a machine");
  const on = form.getByLabel(/^GPU machine/);
  ok(await on.inputValue() === "first" && await on.locator("option").count() === 2,
     "a machine that is still starting is not offered: a session there is refused");
  await on.selectOption("second");
  const start = form.getByRole("button", { name: "Start session" });
  ok(await start.isEnabled(), "a connected one can be chosen");
  machines = [box("first", "connected")];
  await form.getByText("second is gone. Choose another machine.").waitFor({ timeout: 20000 });
  ok(await on.inputValue() === "second" &&
     await start.isDisabled(),
     "a chosen machine that has ended is not replaced by another one without a word");
  await fresh.close();
}

// 4. Activity (/history) Worklog tab
await page.goto(`${BASE}/history`, { waitUntil: "networkidle" });
await page.getByRole("button", { name: "Worklog", exact: true }).click();
await page.getByText(/^Kept in .*\.md$/).waitFor({ timeout: 10000 });
ok(await page.getByText("Loading worklog entries").count() === 0,
   "the worklog says where it is kept, and is loaded");

// 5. Settings (/settings), one topic at a time (Phase 461)
await page.goto(`${BASE}/settings`, { waitUntil: "networkidle" });
const title = (name) => page.getByRole("heading", { name });
await title(/Shadeform API key/i).waitFor({ timeout: 15000 });
ok(await title(/Names for models|External MCP Servers|Spending guardrails|Ping me/i).count() === 0,
   "Settings opens on the clouds alone");
const parts = page.getByRole("navigation", { name: "Settings" });
await parts.getByRole("button", { name: "Notifications" }).click();
await title(/Ping me when/).waitFor({ timeout: 5000 });
await page.reload({ waitUntil: "networkidle" });
await title(/Ping me when/).waitFor({ timeout: 15000 });
ok(await title(/Shadeform API key/i).count() === 0, "each part has an address, and a reload stays there");
const money = page.locator("details", { has: page.locator("summary", { hasText: /^Money/ }) });
ok(/\d of 5 on/.test(await money.locator("summary").innerText())
   && !(await money.getByText("A machine is billing while idle").isVisible()),
   "the notifications are grouped, and say how many are on");
await money.locator("summary").click();
await money.getByLabel("A machine is billing while idle").waitFor({ timeout: 5000 });
// A link to another part, from Settings itself.
await page.keyboard.press("ControlOrMeta+k");
const looked = page.getByRole("dialog").getByRole("textbox");
await looked.fill("spending guardrails");
await looked.press("Enter");
await title("Spending guardrails").waitFor({ timeout: 10000 });
ok(await title(/Ping me when/).count() === 0, "the command palette finds a part by what is in it");
await parts.getByRole("button", { name: "All settings" }).click();
await title(/Shadeform API key/i).waitFor({ timeout: 15000 });
await page.getByRole("heading", { name: /Names for models/i }).waitFor({ timeout: 15000 });
await page.getByRole("heading", { name: /External MCP Servers/i }).waitFor({ timeout: 15000 });
ok(true, "All settings shows them together");

// 5a. A name for a model (Phase 482): what runs is offered, and only a paid API
// asks for the tick. The save goes to the real route.
const served = (route) => route.fulfill({ json: { brains: [
  { ref: "instance:i-1", kind: "instance", label: "Served", model: "org/served", ready: true, location: "cloud_gpu" },
  { ref: "cli:codex", kind: "cli", label: "codex CLI", model: "codex", ready: true, location: "frontier_api" }] } });
await page.route(`${BASE}/brains`, served);
await page.goto(`${BASE}/settings?tab=models`, { waitUntil: "networkidle" });
const standsFor = page.getByLabel("Models it stands for");
const mayCost = page.getByLabel(/bills you for each one/);
const offers = page.getByRole("button", { name: /^\+ / });
await offers.first().waitFor({ timeout: 10000 });
ok(String(await offers.allInnerTexts()) === "+ org/served", "a model that other programs can ask is offered, and no other");
await offers.first().click();
ok(await standsFor.inputValue() === "org/served" && await offers.count() === 0 && await mayCost.count() === 0,
   "one click takes it");
await standsFor.fill("org/served, api:test");
ok(await mayCost.count() === 1, "a paid API asks whether it may cost money");
await standsFor.fill("org/served");
const its = page.getByPlaceholder("coder", { exact: true });
await its.fill("e2e-mine");
await page.getByRole("button", { name: "Save name" }).click();
await page.getByText('Saved the name "e2e-mine".').waitFor({ timeout: 8000 });
await its.fill("e2e-mine");
await page.getByText("This name stands for org/served now.").waitFor({ timeout: 8000 });
ok(true, "a name that is there already says what it stands for");
await its.fill("");
const saved = (await (await fetch(`${BASE}/gateway/aliases`)).json()).aliases["e2e-mine"];
ok(String(saved?.targets) === "org/served" && saved.allow_paid === false, `and it is saved (${JSON.stringify(saved)})`);
await fetch(`${BASE}/gateway/aliases`, { method: "PATCH", headers: { "content-type": "application/json" },
  body: JSON.stringify({ aliases: { "e2e-mine": null } }) });
await page.unroute(`${BASE}/brains`, served);
await page.goto(`${BASE}/settings?tab=all`, { waitUntil: "networkidle" });

// 5b. An alias that gave up says why, and a person can let it wake again
// (Phase 273). The save goes to the real route, which checks every field.
const ALIASES = `${BASE}/gateway/autowake-aliases`;
await fetch(ALIASES, { method: "POST", headers: { "content-type": "application/json" },
  body: JSON.stringify({ name: "e2e/coder", model_id: "Qwen/Qwen3-8B", provider: "lambda",
    instance_type: "gpu_1x_a10", region: "us-east-1", max_active_seconds: 14400,
    idle_timeout_seconds: 900 }) });
const why = "the last 2 wakes each started a machine on which the model did not work";
let gaveUp = true;
await page.route(ALIASES, async (route) => {
  if (route.request().method() !== "GET") {
    const response = await route.fetch();
    if (response.ok()) gaveUp = false;
    return route.fulfill({ response });
  }
  const response = await route.fetch();
  const body = await response.json();
  for (const alias of body.aliases) if (gaveUp) {
    alias.gave_up = true;
    alias.last_refusal = { reason: why, code: "gave_up", at: null };
  }
  return route.fulfill({ response, json: body });
});
await page.goto(`${BASE}/settings?tab=models`, { waitUntil: "domcontentloaded" });
await page.getByText(`Not woken: ${why}`).waitFor({ timeout: 10000 });
ok(true, "an alias that gave up says why on the settings page");
if (process.env.SHOTS) {
  await page.getByText(`Not woken: ${why}`).scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);        // the page is painted in tiles
  await page.screenshot({ path: `${process.env.SHOTS}/alias-gave-up.png` });
}
await page.getByRole("button", { name: "Let it wake again" }).click();
await page.getByText('The next request for "e2e/coder" wakes it.').waitFor({ timeout: 10000 });
await page.getByText(`Not woken: ${why}`).waitFor({ state: "detached", timeout: 10000 });
ok(!gaveUp, "and one click saves it again, so that it can wake");
await page.unroute(ALIASES);
await fetch(`${ALIASES}/e2e/coder`, { method: "DELETE" });

ok(
  pageErrors.length === 0,
  `Zero uncaught page/hydration errors across all 6 routes (saw ${pageErrors.length})`,
);

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nALL PHASE 124 E2E CHECKS PASSED");
process.exit(fail.length ? 1 : 0);
