// Does a page show only what belongs to the thing that is chosen on it?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/late-answers.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
//
// Answers can take seconds, and they can come in another order than they were
// asked for. The check holds them back, chooses something else meanwhile, and
// looks at what the page says: Lambda's machines and prices stood under
// Google's name, and the files of one filesystem under the name of another,
// with Delete buttons that would have deleted the other one's file.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const newPage = async () => {
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  page.setDefaultTimeout(15000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  return page;
};
// Holds every answer to `match` until open() is called; open(answer) gives
// that one instead of the backend's.
const hold = async (page, match) => {
  let release;
  const opened = new Promise((r) => (release = r));
  let asked = 0;
  await page.route(match, async (route) => {
    asked += 1;
    const instead = await opened;
    await (instead ? route.fulfill(instead) : route.continue()).catch(() => {});
  });
  return { open: release, asked: () => asked };
};
const asks = (path, provider) => (url) =>
  url.pathname === path && url.searchParams.get("provider") === provider;
const until = async (test, ms = 5000) => {
  for (const end = Date.now() + ms; Date.now() < end; await sleep(50))
    if (await test()) return true;
  return false;
};

// Opens the Fleet page and waits for the machines in its launch form: before
// them a click can come too early to count.
const openForm = async (page) => {
  await page.goto(BASE, { waitUntil: "domcontentloaded" });
  const google = page.getByRole("button", { name: "Google Cloud", exact: true });
  const gpus = page.locator("form", { has: google }).locator("select").first()
    .locator("option");
  if (!(await until(async () => (await gpus.count()) > 1, 15000)))
    throw new Error("the launch form never got its machines");
};

async function launchForm() {
  const page = await newPage();
  // Whatever the account's default cloud is, the form opens on Lambda here.
  await page.route(`${BASE}/preferences`, (route) => route.abort());
  const google = await hold(page, asks("/instance-types", "gcp"));
  await openForm(page);
  const cloud = (name) => page.getByRole("button", { name, exact: true });
  const form = page.locator("form", { has: cloud("Google Cloud") });
  const [gpu, region, storage] = [0, 1, 2].map((i) => form.locator("select").nth(i));
  const launch = form.getByRole("button", { name: "Launch", exact: true });
  const lambdas = await gpu.locator("option").allInnerTexts();
  await until(async () => (await storage.inputValue()) === "manifold-data", 1500);

  ok((await storage.inputValue()) === "manifold-data",
     `the filesystem of the region is proposed (${await region.inputValue()}: ${await storage.inputValue()})`);
  await storage.selectOption({ index: (await storage.locator("option").count()) - 1 });
  const none = await storage.inputValue();
  const other = await gpu.locator("option:not([disabled])").nth(1).getAttribute("value");
  await gpu.selectOption(other);
  await sleep(300);
  ok((await storage.inputValue()) === none, "a chosen \"none\" stays when the GPU changes");

  await cloud("Google Cloud").click();
  await until(() => google.asked() > 0);
  await sleep(300);
  const shown = await gpu.locator("option").allInnerTexts();
  ok(!shown.some((t) => lambdas.includes(t)),
     `Lambda's machines do not stand under Google's name (${shown.length} shown)`);
  ok(await launch.isDisabled(), "nothing can be launched before Google has answered");
  ok(!/wired up|offered no GPUs/.test(await page.locator("body").innerText()),
     "no answer yet is not told as \"nothing there\"");

  await cloud("Lambda AI").click();
  await until(async () => (await gpu.locator("option").count()) === lambdas.length);
  google.open();
  await sleep(1000);
  ok(JSON.stringify(await gpu.locator("option").allInnerTexts()) === JSON.stringify(lambdas),
     "Google's late answer does not replace Lambda's machines");
  ok((await storage.inputValue()) === "manifold-data" || (await storage.inputValue()) === none,
     "a storage that exists on Lambda is chosen");
  await page.close();
}

async function silentGoogle() {
  const page = await newPage();
  await page.route(`${BASE}/preferences`, (route) => route.abort());
  const expired = asks("/instance-types", "gcp");
  await page.route(expired, (route) =>
    route.fulfill({ status: 503, json: { detail: "Google sign-in has expired." } }));
  await openForm(page);
  const lambda = page.getByRole("button", { name: "Lambda AI", exact: true });
  await page.getByRole("button", { name: "Google Cloud", exact: true }).click();
  await page.getByText("Google sign-in has expired.").first().waitFor();
  const there = await lambda.count();
  ok(there === 1, "after Google refused, Lambda can still be chosen");
  if (there) {
    await lambda.click();
    ok(await until(async () => await page.getByRole("button", { name: "Launch", exact: true }).isEnabled()),
       "and can be launched on");
    await page.getByRole("button", { name: "Google Cloud", exact: true }).click();
    await page.getByText("Google sign-in has expired.").first().waitFor();
    await page.unroute(expired);
    await page.getByRole("button", { name: "Try again" }).click();
    ok(await until(async () => await page.getByRole("button", { name: "Launch", exact: true }).isEnabled()),
       "Google is asked once more without a reload");
  }
  await page.close();
}

async function hardwareGuide() {
  const page = await newPage();
  await page.route(`${BASE}/preferences`, (route) => route.abort());
  const lambda = await hold(page, asks("/gpu-guide", "lambda"));
  const rung = (name) => ({
    instance_type: name, family: name, gpu_count: 1, era: "", vram_total_gib: 24,
    price_usd_per_hour: 1, price_per_gib_hour: null, available_now: true,
    regions_offered: [], good_for: "", fits: null, step_up_when: "", note: "",
  });
  await page.route(asks("/gpu-guide", "gcp"), (route) =>
    route.fulfill({ json: { rungs: [rung("GOOGLES-GPU")], fits_basis: "" } }));
  await openForm(page);
  await page.getByText("Which GPU do I need?").click();
  await until(() => lambda.asked() > 0);
  await page.getByRole("button", { name: "Google Cloud", exact: true }).click();
  await page.getByText("GOOGLES-GPU").waitFor();
  lambda.open({ json: { rungs: [rung("LAMBDAS-GPU")], fits_basis: "" } });
  await sleep(800);
  ok((await page.getByText("GOOGLES-GPU").count()) === 1
     && (await page.getByText("LAMBDAS-GPU").count()) === 0,
     "the hardware guide stays with the chosen cloud");
  await page.close();
}

async function storageFiles() {
  const page = await newPage();
  const volume = (name) => ({
    name, id: name, mount_point: `/lambda/nfs/${name}`, region: "us-east-1",
    is_in_use: false, bytes_used: 0,
  });
  await page.route(`${BASE}/filesystems`, (route) =>
    route.fulfill({ json: { filesystems: [volume("first"), volume("second")] } }));
  const files = (fs) => (url) =>
    url.pathname === "/storage/files" && url.searchParams.get("filesystem") === fs;
  await page.route(files("first"), (route) =>
    route.fulfill({ json: { files: [
      { key: "models/best.safetensors", size_bytes: 7, last_modified: "2026-12-01T00:00:00+00:00" },
    ] } }));
  const second = await hold(page, files("second"));
  await page.route(`${BASE}/filesystems`, (route) =>
    route.fulfill({ status: 503, json: { detail: "Lambda did not answer." } }), { times: 1 });
  await page.goto(`${BASE}/storage`, { waitUntil: "domcontentloaded" });
  await page.getByText("Lambda did not answer.").waitFor();
  ok(!/No filesystems yet/.test(await page.locator("body").innerText()),
     "a list that could not be read is not told as empty");
  await page.getByRole("button", { name: "Try again" }).click();
  const row = page.getByRole("cell", { name: "models/best.safetensors", exact: true });
  await row.waitFor();
  await page.locator("select", { has: page.locator('option[value="second"]') }).first()
    .selectOption("second");
  await until(() => second.asked() > 0);
  await sleep(300);
  ok((await row.count()) === 0,
     "the first filesystem's files are gone once the second is chosen");
  ok(/Loading the files of second/.test(await page.locator("body").innerText()),
     "the page says that it is loading the second one's");
  second.open({ status: 502, json: { detail: "The storage did not answer." } });
  await page.getByText("The storage did not answer.").waitFor();
  ok((await row.count()) === 0, "nor are they shown when the second cannot be read");
  await page.close();
}

async function modelFit() {
  const page = await newPage();
  const about = (model) => (url) =>
    url.pathname === "/estimate/model-fit" && url.searchParams.get("model") === model;
  const verdict = (model) => ({ json: {
    model, instance_type: "x", params_b: 1, vram_gb: 1, est_weights_gb: 2,
    verdict: "no", note: `${model} will not fit.`, basis: "",
  } });
  await page.route(about("org/small"), (route) => route.fulfill(verdict("org/small")));
  const big = await hold(page, about("org/big"));
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.locator("select", { has: page.locator('option[value="vllm-serve"]') })
    .first().selectOption("vllm-serve");
  await page.getByLabel("Auto-manage the instance for this job").check();
  const model = page.getByLabel(/^model_id/).first();
  const note = (name) => page.getByText(`${name} will not fit.`).count();
  await model.fill("org/big");
  ok(await until(() => big.asked() > 0), "the Jobs page asks whether the model fits");
  await model.fill("org/small");
  ok(await until(() => note("org/small")), "and says so when it does not");
  big.open(verdict("org/big"));
  await sleep(800);
  ok((await note("org/small")) === 1 && (await note("org/big")) === 0,
     "a late verdict on the model before does not replace it");
  await page.close();
}

async function jobPreview() {
  const page = await newPage();
  const values = (route) => route.request().postDataJSON() ?? {};
  let letLate;
  const late = new Promise((r) => (letLate = r));
  let asked = false;
  await page.route(`${BASE}/templates/vllm-serve/render`, async (route) => {
    const { model_id: model } = values(route);
    if (model === "org/bad")
      return route.fulfill({ status: 400, json: { detail: "That model name is not allowed." } });
    if (model === "org/late") {
      asked = true;
      await late;
    }
    await route.fulfill({ json: {
      template_name: "vllm-serve", rendered: `serve: ${model}`, param_line_mapping: {},
    } }).catch(() => {});
  });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.locator("select", { has: page.locator('option[value="vllm-serve"]') })
    .first().selectOption("vllm-serve");
  const model = page.getByLabel(/^model_id/).first();
  const shows = (name) => page.getByText(`serve: ${name}`, { exact: true }).count();
  await model.fill("org/late");
  await until(() => asked);
  await model.fill("org/new");
  ok(await until(() => shows("org/new")), "the preview shows the values in the form");
  letLate();
  await sleep(800);
  ok((await shows("org/new")) === 1, "a late preview of the values before does not replace it");
  await model.fill("org/bad");
  ok(await until(async () => (await page.getByText("That model name is not allowed.").count()) === 1
     && !(await shows("org/new"))),
     "values that cannot be previewed get the reason, not the old preview");
  await page.close();
}

const checks = [launchForm, silentGoogle, hardwareGuide, storageFiles, modelFit, jobPreview];
await Promise.all(checks.map((check) =>
  check().catch((e) => ok(false, `${check.name}: ${e.message.split("\n")[0]}`))));
await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} check(s) failed`);
  process.exit(1);
}
console.log("\nall good");
