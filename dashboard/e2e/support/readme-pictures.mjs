// Takes the pictures of the README again. Not a check: run it when the pages
// look different from docs/images/.
//
//   cd dashboard && npm run build                       # the backend serves out/
//   npm i --no-save playwright
//   uv run --project ../backend python ../backend/desktop.py --demo     # terminal 1
//   BASE=<its address> node e2e/support/readme-pictures.mjs             # terminal 2
//
// The demo's machines are invented and so are these jobs, which it runs at once.
// The Workbench needs a model that works, so its session is a real one in a
// throwaway repository with a scripted model (live-session.mjs).
// OUT=<folder> puts the pictures somewhere else.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { check, until } from "./live-session.mjs";
import { visit } from "./visit.mjs";

const BASE = (process.env.BASE || "").replace(/\/+$/, "");
const OUT = process.env.OUT ||
  path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../docs/images");
const SIZE = { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1.5 };

const ask = async (url, body) => {
  const answer = await fetch(BASE + url, body && {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const said = await answer.json();
  if (!answer.ok) throw new Error(`${url}: ${JSON.stringify(said.detail)}`);
  return said;
};
const settled = async (page) => {
  await page.waitForLoadState("networkidle").catch(() => {});   // some pages keep a stream open
  await page.waitForTimeout(1500);
};

// -- the demo ---------------------------------------------------------------------

// "A model of your own", from the teacher to the model that answers.
const JOBS = [
  ["llm-synthesize", { input_path: "prompts.jsonl", instruction: "Answer as our support team would." }],
  ["axolotl-finetune", { config_path: "support-7b.yaml", output_dir: "support-lora" }],
  ["lora-merge", { adapter_dir: "support-lora", output_name: "support-7b" }],
  ["whisper-batch", {}],
  ["vllm-serve", { model_id: "Qwen/Qwen3-8B", extra_args: "--max-num-seqs 8" }],
];

async function demo() {
  if (!(await ask("/settings/status")).demo) throw new Error(`${BASE} is not the demo`);
  for (const [template, parameters] of JOBS) {
    const { task } = await ask("/tasks", { template, parameters });
    if (template !== "vllm-serve") {
      await until(`${template} to end`, async () =>
        !["queued", "running"].includes((await ask(`/tasks/${task.id}`)).status), 30000);
    }
  }
  await until("the model to answer", async () =>
    (await ask("/brains")).brains.some((b) => b.model === "Qwen/Qwen3-8B" && b.ready), 30000);

  const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
  const page = await browser.newPage(SIZE);
  page.setDefaultTimeout(15000);
  // Nothing on these pages may change something. A plan only computes.
  await page.route("**/*", (r) =>
    r.request().method() === "GET" || r.request().url() === `${BASE}/models/plan`
      ? r.continue() : r.abort());
  const open = async (url, asksFor, height) => {
    await page.setViewportSize({ ...SIZE.viewport, height });
    await visit(page, BASE + url, asksFor);
    await settled(page);
  };
  const take = (name) => page.screenshot({ path: path.join(OUT, `${name}.png`) });

  await open("/", "/instances", 1210);          // the form and the machine below it
  await take("dashboard");
  await open("/models", "/local-runners", 960);
  await page.getByRole("button", { name: "+ Deploy Any Model" }).click();
  await page.getByRole("button", { name: "Qwen3 8B" }).click();
  await page.getByRole("button", { name: "Preview Serving Plan" }).click();
  await page.getByRole("button", { name: "Launch & Serve Model" }).waitFor();
  await settled(page);
  await take("models");
  await open("/jobs", "/templates", 860);
  await take("jobs");
  await open("/storage", "/filesystems", 880);
  await take("storage");
  await open("/autopilot", "/brains", 640);     // not the list below: it names programs of this computer
  await page.getByPlaceholder(/^e\.g\. "Run the gpu-smoke job/).fill(
    "Run the gpu-smoke job on this instance and report whether the GPU is healthy, then stop.");
  await page.waitForTimeout(500);               // the button's change of colour
  await take("autopilot");
  await browser.close();
}

// -- the Workbench ------------------------------------------------------------------

const files = {
  "prices.py": [
    "def with_discount(price, percent):",
    '    """The price after a discount, never below zero."""',
    "    return price - percent",
    "",
  ].join("\n"),
  "test_prices.py": [
    "from prices import with_discount",
    "",
    "assert with_discount(80, 25) == 60",
    'print("1 passed")',
    "",
  ].join("\n"),
};
const TASK = "The discount in prices.py is wrong. Find out why, fix it and run the test.";
const STEPS = [
  ["read_file", { path: "prices.py" }],
  ["read_file", { path: "test_prices.py" }],
  ["edit_file", { path: "prices.py", old_text: "return price - percent",
    new_text: "return max(0, price - price * percent / 100)" }],
  ["run_shell", { command: "python3 test_prices.py" }],
  "It took the percentage off as an amount: 25 % of 80 is 20, not 25. The test passes now.",
];
const answer = ({ messages }) => STEPS[messages.filter((m) => m.role === "tool").length];

if (!BASE) throw new Error("BASE is missing: the address of the demo");
await demo();
await check({ files, models: ["scripted-coder"], answer }, async (place) => {
  const { base, token, repo, call } = place;
  await call("POST", "/harness/local-folders", { path: repo });
  const { status, body } = await call("POST", "/harness/sessions", {
    model: "local:e2e/scripted-coder", workspace_kind: "local", workspace_root: repo,
    sandbox: "host", message: TASK, title: "Fix the discount" });
  if (status >= 300) throw new Error(JSON.stringify(body.detail));
  const page = await place.page.context().browser().newPage(
    { ...SIZE, viewport: { ...SIZE.viewport, height: 1100 } });
  await visit(page, `${base}/workbench/?token=${token}&session=${body.id}`, "/harness/sessions");
  await page.getByRole("button", { name: "Approve", exact: true }).waitFor();
  await page.getByRole("button", { name: "Expand" }).last().click();     // the change to prices.py
  await settled(page);
  await page.screenshot({ path: path.join(OUT, "workbench.png"),
    clip: { x: 0, y: 0, width: SIZE.viewport.width, height: 970 } });
});
