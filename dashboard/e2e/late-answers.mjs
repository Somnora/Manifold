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
// with Delete buttons that would have deleted the other one's file. In the
// wizard the plan and price of one model stayed while another one was sent.
import { chromium } from "playwright";
import { visit } from "./support/visit.mjs";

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
const until = async (test, ms = 10000) => {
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

// Two clouds with few enough things that every choice is known.
async function smallWorld(page) {
  await page.route(`${BASE}/preferences`, (route) => route.abort());
  const type = (price, capacity, offered) => ({
    description: `${price} dollar GPU`, gpu_description: "", price_usd_per_hour: price,
    specs: { gpus: 1, vcpus: 8, memory_gib: 64 },
    regions_with_capacity: capacity, regions_offered: offered,
  });
  const disk = (name, region) => ({
    name, id: name, region, mount_point: `/lambda/nfs/${name}`, is_in_use: false, bytes_used: 0,
  });
  const answer = (match, json) => page.route(match, (route) =>
    route.request().method() === "GET" ? route.fulfill({ json }) : route.fallback());
  await answer(asks("/instance-types", "lambda"),
    { cheap: type(1, ["r1", "r2"]), dear: type(2, ["r2", "r3"]) });
  await answer(asks("/instance-types", "gcp"), { google: type(3, null, ["x1-a", "x2-a"]) });
  await answer(asks("/regions", "lambda"),
    { regions: ["r1", "r2", "r3"].map((code) => ({ code, name: code })) });
  await answer(asks("/regions", "gcp"),
    { regions: ["x1-a", "x2-a"].map((code) => ({ code, name: code })) });
  await answer(`${BASE}/filesystems`,
    { filesystems: [disk("two", "r2"), disk("also-two", "r2"), disk("three", "r3")] });
  await answer(`${BASE}/volumes`, { price_basis: "", volumes: [{
    name: "vol", zone: "x2-a", size_gb: 10, status: "READY", attached_to: [], used_by: [], mount_point: "/data",
    list_price_usd_per_month: 1, known_to_manifold: true, formatted_at: "2026-12-01T00:00:00+00:00",
  }] });
}

// What is chosen first limits what can be chosen after it. The form has to send
// what it shows.
async function launchChoices() {
  const page = await newPage();
  await smallWorld(page);
  const sent = [];
  await page.route(`${BASE}/instances`, (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 202, json: { launch: { id: "l1" } } });
  });
  await openForm(page);
  const cloud = (name) => page.getByRole("button", { name, exact: true });
  const form = page.locator("form", { has: cloud("Google Cloud") });
  const [gpu, region, storage] = [0, 1, 2].map((i) => form.locator("select").nth(i));
  const button = form.getByRole("button", { name: "Launch", exact: true });
  const shown = async () => [await region.inputValue(), await storage.inputValue()].join(" ");
  const launched = async () => {
    const before = sent.length;
    await button.click();
    await until(() => sent.length > before);
    return sent.at(-1);
  };

  ok((await shown()) === "r2 two", `a region with a filesystem is proposed (${await shown()})`);
  await region.selectOption("r1");
  const none = await storage.inputValue();
  let body = await launched();
  ok(body.region === "r1" && body.filesystem === "" && none !== "two",
     `a region without one is launched in without one (${body.region}, "${body.filesystem}")`);
  await gpu.selectOption("dear");
  ok(await until(async () => (await shown()) === "r2 two"),
     `a GPU that is not there moves the region (${await shown()})`);

  await form.getByText("More options").click();
  await form.locator("select", { hasText: "+ attach another filesystem" }).selectOption("also-two");
  body = await launched();
  ok(JSON.stringify(body.extra_filesystems) === '["also-two"]', "a second filesystem is attached");
  await storage.selectOption("also-two");
  body = await launched();
  ok(body.filesystem === "also-two" && !body.extra_filesystems,
     `it is not attached twice when it becomes the first (${JSON.stringify(body.extra_filesystems)})`);
  await region.selectOption("r3");
  body = await launched();
  ok(body.filesystem === "three" && !body.extra_filesystems,
     `nor sent to another region (${body.filesystem}, ${JSON.stringify(body.extra_filesystems)})`);

  await cloud("Google Cloud").click();
  await until(async () => (await region.inputValue()) === "x1-a");
  await storage.selectOption("vol");
  ok(await until(async () => (await region.inputValue()) === "x2-a"), "a volume brings its zone");
  await region.selectOption("x1-a", { timeout: 1000 }).catch(() => {});
  body = await launched();
  ok(body.provider === "gcp" && body.region === "x2-a" && body.filesystem === "vol",
     `and is never sent with another zone (${body.region}, ${body.filesystem})`);
  await storage.selectOption({ index: 1 });
  ok(await region.isEnabled(), "without it the zone can be chosen again");
  await page.close();
}

// A watch that launches by itself attaches a filesystem, which has to be in the
// region that is watched.
async function capacityWatch() {
  const page = await newPage();
  await smallWorld(page);
  const sent = [];
  await page.route(`${BASE}/watches`, (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    sent.push(route.request().postDataJSON());
    return sleep(300).then(() => route.fulfill({ status: 201, json: { watch: {} } }));
  });
  await page.goto(BASE, { waitUntil: "domcontentloaded" });
  const button = page.getByRole("button", { name: "Watch", exact: true });
  const form = page.locator("form", { has: button });
  const opens = page.getByRole("button", { name: "Watch for a GPU" });
  // On GitHub twenty pages open at the same time, and one took more than five seconds.
  await until(async () => { await opens.click({ timeout: 500 }).catch(() => {}); return button.isVisible(); }, 30000);
  await until(() => button.isEnabled(), 15000);
  await form.getByLabel("Launch it at once").check();
  // Two clicks made two watches, which would have launched two machines.
  await button.dblclick();
  await until(() => sent.length);
  await sleep(600);
  ok(sent.length === 1, `a double click makes one watch (${sent.length})`);
  const [region, storage] = [1, 2].map((i) => form.locator("select").nth(i));
  const watched = async () => {
    const before = sent.length;
    await button.click();
    await until(() => sent.length > before);
    await until(() => button.isEnabled());
    return `${sent.at(-1)?.region} ${sent.at(-1)?.filesystem}`;
  };
  let got = await watched();
  ok(got === "r2 two", `a watch starts where your files are (${got})`);
  await region.selectOption("r3");
  got = await watched();
  ok(got === "r3 three", `another region brings its own filesystem (${got})`);
  await region.selectOption("r1");
  ok(await button.isDisabled() && (await storage.inputValue()) === ""
     && (await page.getByText(/you have none in r1/).count()) === 1,
     "without one there it says so, instead of being refused");
  await region.selectOption("");
  ok(await button.isDisabled() && (await page.getByText(/a filesystem belongs to one region/).count()) === 1,
     "a machine that is launched at once needs its region");
  await form.getByLabel("Launch it at once").uncheck();
  ok(await button.isEnabled(), "only watching needs none");
  got = await watched();
  ok(got === "undefined undefined", `any region can be watched (${got})`);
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
  const many = [...Array(60).keys()].map((i) => ({
    ...rung(`GPU${i}`), instance_type: `cloud${i % 3}:GPU${i}`, available_now: i > 57 }));
  await page.route(asks("/gpu-guide", "shadeform"), (route) =>
    route.fulfill({ json: { rungs: many, fits_basis: "" } }));
  await page.getByRole("button", { name: "Shadeform", exact: true }).click();
  await page.getByText("GPU59", { exact: true }).waitFor();
  const short = await page.getByText(/^GPU\d+$/).count();
  await page.getByRole("button", { name: "Show the 58 that are out of capacity too" }).click();
  ok(short === 2 && (await page.getByText(/^GPU\d+$/).count()) === 60
     && (await page.getByText("cloud1", { exact: true }).count()) === 20,
     `of a long list it shows first what can be had, and whose it is (${short})`);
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
    url.pathname === "/storage/folder" && url.searchParams.get("filesystem") === fs;
  await page.route(files("first"), (route) =>
    route.fulfill({ json: { folder: "", folders: [], files: [
      { key: "best.safetensors", size_bytes: 7, last_modified: "2026-12-01T00:00:00+00:00" },
    ] } }));
  const second = await hold(page, files("second"));
  await page.route(`${BASE}/filesystems`, (route) =>
    route.fulfill({ status: 503, json: { detail: "Lambda did not answer." } }), { times: 1 });
  await page.goto(`${BASE}/storage`, { waitUntil: "domcontentloaded" });
  await page.getByText("Lambda did not answer.").waitFor();
  ok(!/No filesystems yet/.test(await page.locator("body").innerText()),
     "a list that could not be read is not told as empty");
  await page.getByRole("button", { name: "Try again" }).click();
  const row = page.getByRole("cell", { name: "best.safetensors", exact: true });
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
  await page.getByLabel("only for this job").check();
  const model = page.locator('[name="model_id"]');
  const note = (name) => page.getByText(`${name} will not fit.`).count();
  await model.fill("org/big");
  ok(await until(() => big.asked() > 0), "the Jobs page asks whether the model fits");
  await model.fill("org/small");
  ok(await until(() => note("org/small")), "and says so when it does not");
  big.open(verdict("org/big"));
  await sleep(800);
  ok((await note("org/small")) === 1 && (await note("org/big")) === 0,
     "a late verdict on the model before does not replace it");
  // A model of one's own is read where the job will find it (Phase 626).
  const asked = [];
  await page.route((url) => url.pathname === "/estimate/model-fit", (route) => {
    const said = new URL(route.request().url()).searchParams;
    asked.push([said.get("model"), said.get("filesystem")].join(" on "));
    return route.fulfill(verdict(said.get("model")));
  });
  await model.fill("/data/models/mails");
  ok(await until(() => note("/data/models/mails")) &&
     asked.at(-1) === "/data/models/mails on manifold-data",
     `a model of one's own is looked at on the filesystem of the job (${asked})`);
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
  const model = page.locator('[name="model_id"]');
  const shows = (name) => page.getByText(`serve: ${name}`, { exact: true }).count();
  await page.getByRole("button", { name: "Show what will run" }).click();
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
  await model.fill("https://hf.co/org/copied");
  ok(await model.inputValue() === "org/copied" && await until(() => shows("org/copied")),
     "a pasted link becomes the name in a job's form");
  const file = "https://huggingface.co/org/some-GGUF/blob/main/some-Q4_K_M.gguf";
  await model.fill(file);
  ok(await model.inputValue() === file, "and one to a single file is left for the backend to answer");
  await page.close();
}

async function deployWizard() {
  const page = await newPage();
  const machine = (type, price, more = {}) => ({
    kind: "launch", provider: "lambda", instance_type: type, verdict: "fits",
    price_usd_per_hour: price, regions_with_capacity: ["us-east-1"], notes: [], ...more });
  const running = machine("gpu_1x_a10", 1.29, {
    kind: "existing", instance_id: "i-1", verdict: "tight", regions_with_capacity: [] });
  const big = machine("gpu_1x_h100_pcie", 3.29, { notes: ["context lowered to 24000 tokens"] });
  let letPlan = Promise.resolve();
  const sent = [];
  await page.route((url) => url.pathname === "/models/plan", async (route) => {
    await letPlan;
    return route.fulfill({ json: { verdict: "tight", engine: "vllm", deployable: true,
      hourly_cost_usd: 1.29, hardware: running, candidates: [running, big], warnings: [] } });
  });
  await page.route((url) => url.pathname === "/models/deploy", (route) => {
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 409, json: { detail: "The budget is used up." } });
  });
  await page.setViewportSize({ width: 1400, height: 600 });
  await visit(page, `${BASE}/models`, "/local-runners");
  const shelf = await hold(page, (url) => url.pathname === "/model-presets");
  await page.getByRole("button", { name: "+ Deploy Any Model" }).click();
  const model = page.locator("#deploy-model");
  await model.click();
  shelf.open();
  await page.getByRole("group", { name: "GPU they need" }).waitFor();
  await page.keyboard.type("org/small-7b");
  ok(await model.inputValue() === "org/small-7b",
     `no suggestion comes into the field that somebody writes in (${await model.inputValue()})`);
  const preview = page.getByTestId("compile-plan-btn");
  const plan = page.getByTestId("serving-plan-preview");
  const launch = page.getByRole("button", { name: "Launch and run it" });
  const disks = await hold(page, (url) => url.pathname === "/filesystems");
  await preview.click();
  await plan.waitFor();
  ok(await until(() => plan.evaluate((el) => {
    const { x, y } = el.getBoundingClientRect();
    return [20, 200].every((down) => el.contains(document.elementFromPoint(x + 20, y + down)));
  })), "the machines that were found come into view in a low window");
  ok(await plan.getByText("$1.29/hr (running already)").count() === 1
     && await page.getByRole("button", { name: "Run it on this machine" }).count() === 1
     && await launch.count() === 0, "the wizard says that a machine is running already");
  await plan.getByText("Lambda AI · gpu_1x_h100_pcie").click();
  ok(await launch.isDisabled(), "nothing is launched while the filesystems are still loading");
  disks.open({ json: { filesystems: [{ id: "f", name: "home", region: "us-east-1",
    mount_point: "/lambda/nfs/home", is_in_use: false, bytes_used: 0 }] } });
  await until(() => launch.isEnabled());
  ok(await plan.getByLabel(/^Filesystem/).inputValue() === "home", "then the one there is proposed");
  ok(await plan.getByText("$3.29/hr", { exact: true }).count() === 1
     && await plan.getByText("context lowered to 24000 tokens").count() === 1
     && await launch.count() === 1, "another machine brings its own price and notes");

  await launch.click();
  const refusal = page.getByText("The budget is used up.");
  await refusal.waitFor();
  const { x, y, width, height } = await refusal.boundingBox();
  ok(await refusal.evaluate((el, [x, y]) => el.contains(document.elementFromPoint(x, y)),
    [x + width / 2, y + height / 2]), "a refusal is in view beside the button");
  ok(sent.length === 1 && sent[0].model_id === "org/small-7b"
     && sent[0].instance_type === "gpu_1x_h100_pcie" && sent[0].filesystem === "home",
     `what was shown is what is sent (${JSON.stringify(sent)})`);

  await model.fill("org/large-70b");
  ok(await plan.count() === 0 && await page.getByText("The form has changed").count() === 1,
     "another model takes the plan of the one before away");
  let release;
  letPlan = new Promise((r) => (release = r));
  await preview.click();
  await model.fill("org/other");
  release();
  await until(() => preview.isEnabled());
  ok(await plan.count() === 0, "so it does when the plan comes late");
  await model.fill("org/large-70b");
  ok(await plan.count() === 1, "and it is there for the model it was made for");
  await page.close();
}

// A Google volume decides the zone, and the zone does away with the volume.
async function modelOnAVolume() {
  const page = await newPage();
  const sent = [];
  const volume = (name, zone, more = {}) => ({
    name, zone, size_gb: 100, status: "READY", attached_to: [], used_by: [], mount_point: "/data",
    list_price_usd_per_month: 10, known_to_manifold: true, ...more });
  const machine = { kind: "launch", provider: "gcp", instance_type: "eight", verdict: "fits",
    price_usd_per_hour: 3, price_basis_region: "us-x1", regions_with_capacity: [],
    regions_offered: ["asia-x1-a", "us-x1-a", "us-x1-b"], notes: [] };
  await page.route((url) => url.pathname === "/models/plan", (route) =>
    route.fulfill({ json: { verdict: "fits", engine: "vllm", deployable: true,
      hourly_cost_usd: 3, hardware: machine, candidates: [machine], warnings: [] } }));
  await page.route((url) => url.pathname === "/models/deploy", (route) => {
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 409, json: { detail: "The budget is used up." } });
  });
  let asked = 0;
  await page.route(`${BASE}/volumes`, (route) => {
    asked += 1;
    return route.fulfill({ json: { price_basis: "", volumes: [volume("mine", "us-x1-b"),
      volume("taken", "us-x1-a", { attached_to: ["box"], used_by: ["box"] }), volume("far", "eu-x1-a")] } });
  });
  await visit(page, `${BASE}/models`, "/local-runners");
  await page.getByRole("button", { name: "+ Deploy Any Model" }).click();
  await page.locator("#deploy-model").fill("org/large-70b");
  ok(asked === 0, "Google is not asked for volumes before one of its machines is chosen");
  await page.getByTestId("compile-plan-btn").click();
  const zone = page.getByRole("dialog").getByLabel(/^Region/);
  const storage = page.getByLabel("Google volume (optional)");
  await storage.locator("option", { hasText: "mine" }).waitFor({ state: "attached" });
  ok(await zone.inputValue() === "us-x1-a" && await storage.inputValue() === "",
     `a zone is proposed that the price is for (${await zone.inputValue()})`);
  ok(await storage.locator("option:disabled").count() === 2,
     "a volume that is in use or elsewhere cannot be chosen");
  const launch = page.getByRole("button", { name: "Launch and run it" });
  const launched = async () => {
    const before = sent.length;
    await launch.click();
    await until(() => sent.length > before && launch.isEnabled());
    return `${sent.at(-1).region} ${sent.at(-1).filesystem}`;
  };
  await storage.selectOption("mine");
  ok(await zone.inputValue() === "us-x1-b" && await launched() === "us-x1-b mine",
     "a volume brings its zone along");
  await zone.selectOption("us-x1-a");
  ok(await storage.inputValue() === "" && await launched() === "us-x1-a undefined",
     "another zone is launched in without it");
  await page.close();
}

// A model that only runs with the Python from its repo (Phase 385): the wizard
// asks for a yes where the policy permits one, and says why where it does not.
async function codeFromTheRepo() {
  const page = await newPage();
  const planned = [];
  const deployed = [];
  let permitted = false;
  await page.route((url) => url.pathname === "/models/plan", async (route) => {
    const body = route.request().postDataJSON();
    planned.push(body);
    if (!permitted) return route.continue();
    const machine = { kind: "launch", provider: "lambda", instance_type: "gpu_1x_h100_pcie",
      verdict: "fits", price_usd_per_hour: 3.29, regions_offered: ["us-east-1"], notes: [] };
    const needs = body.model_id !== "org/plain";
    return route.fulfill({ json: { verdict: "fits", engine: "vllm", hourly_cost_usd: 3.29,
      requires_remote_code: needs, remote_code_refused: null,
      deployable: !needs || body.allow_remote_code, hardware: machine, candidates: [machine],
      warnings: [] } });
  });
  await page.route((url) => url.pathname === "/models/deploy", (route) => {
    deployed.push(route.request().postDataJSON());
    return route.fulfill({ status: 409, json: { detail: "The budget is used up." } });
  });
  await visit(page, `${BASE}/models`, "/local-runners");
  await page.getByRole("button", { name: "+ Deploy Any Model" }).click();
  const model = page.locator("#deploy-model");
  const preview = page.getByTestId("compile-plan-btn");
  const plan = page.getByTestId("serving-plan-preview");
  const notice = page.getByTestId("repo-code");
  const yes = notice.getByRole("checkbox");
  const launch = page.getByRole("button", { name: "Launch and run it" });

  await model.fill("moonshotai/Kimi-K2-Instruct");
  await preview.click();
  await notice.waitFor();
  ok(await notice.getByText("there is no policy.yaml").count() === 1 && await yes.count() === 0,
     "without a policy that permits it nobody is asked for a yes");

  permitted = true;
  // As somebody copies it from the model's page: the name is what is sent below.
  await model.fill("https://huggingface.co/org/own-code/tree/main?library=vllm");
  ok(await model.inputValue() === "org/own-code", "a pasted link becomes the model's name");
  ok(await notice.count() === 0, "what was said about one model is not said about the next");
  await preview.click();
  await plan.waitFor();
  ok(await launch.isDisabled() && !(await yes.isChecked()), "nothing is launched without a yes");
  await yes.check();
  ok(await plan.count() === 0, "a yes asks for a new plan");
  await preview.click();
  await plan.waitFor();
  await launch.click();
  await until(() => deployed.length === 1);
  ok(planned.at(-1).allow_remote_code === true && deployed[0].allow_remote_code === true
     && deployed[0].model_id === "org/own-code", "and it is sent with the launch");

  await page.getByText("The budget is used up.").waitFor();
  await model.fill("org/plain");
  await preview.click();
  await plan.waitFor();
  ok(planned.at(-1).allow_remote_code === false && await notice.count() === 0,
     "the yes was for that model alone");
  await page.close();
}

// After the wizard: a machine takes up to 40 minutes, and the page said "No
// models serving yet. Click + Deploy Any Model" while it already cost money.
async function deployedModel() {
  const page = await newPage();
  const MODEL = "org/on-its-way";
  const machine = { kind: "launch", provider: "lambda", instance_type: "gpu_1x_a10",
    verdict: "fits", price_usd_per_hour: 1.29, regions_with_capacity: ["us-east-1"], notes: [] };
  const job = { id: "t-1", created_at: "", template: "vllm-serve", parameters: {}, serves: MODEL,
    status: "queued", instance_id: null, finished_at: null, error: null,
    waiting_reason: "its machine is not ready yet: booting" };
  let jobs = [], brains = [], keys = [], deployed = 0;
  const answer = (path, json) => page.route((url) => url.pathname === path,
    (route) => route.fulfill({ json: json(route.request()) }));
  await answer("/models/plan", () => ({ verdict: "fits", engine: "vllm", deployable: true,
    hourly_cost_usd: 1.29, hardware: machine, candidates: [machine], warnings: [] }));
  await answer("/tasks", () => ({ tasks: jobs }));
  await answer("/brains", () => ({ brains }));
  await answer("/ssh-keys", (request) => {
    if (request.method() === "POST") keys = ["mine"];
    return { ssh_keys: keys, default: "", opens: { mine: true }, name: "mine", added: true, made: false };
  });
  await answer("/models/deploy", () => { deployed += 1; jobs = [job]; return {}; });
  await visit(page, `${BASE}/models`, "/local-runners");
  const none = page.getByText("No models serving yet.");
  ok(await none.waitFor().then(() => true, () => false), "without a model the page says how to get one");
  await page.getByRole("button", { name: "+ Deploy Any Model" }).click();
  await page.locator("#deploy-model").fill(MODEL);
  await page.getByTestId("compile-plan-btn").click();
  const add = page.getByRole("button", { name: /^Add this computer/ });
  await add.click();
  // The button is called "Adding..." meanwhile.
  ok(await until(async () => !(await add.count())
       && await page.getByText('Added to your Lambda account as "mine".').count() === 1),
     "a missing SSH key can be added where the model is deployed");
  await page.getByRole("button", { name: "Launch and run it" }).click();
  const row = page.getByTestId("server-not-yet");
  const says = async (...words) => (await until(async () => {
    const text = await row.count() === 1 ? await row.innerText() : "";
    return words.every((word) => text.includes(word));
  }, 9000)) || (await row.allInnerTexts()).join();
  let is = await says(MODEL, "its machine is not ready yet: booting", "waiting");
  ok(is === true && deployed === 1 && await none.count() === 0,
     `then the page shows the model and what it waits for (${is})`);
  jobs = [{ ...job, status: "failed", error: "its launch ended: no capacity", finished_at: new Date().toISOString() }];
  is = await says(MODEL, "its launch ended: no capacity", "ended");
  ok(is === true, `one that did not come up stays with its reason (${is})`);
  jobs = [{ ...job, status: "running", instance_id: "i-1", waiting_reason: null }];
  brains = [{ ref: "instance:i-1:8000", kind: "instance", label: MODEL, model: MODEL, detail: "",
    ready: true, engine: "vllm", location: "cloud_gpu" }];
  ok(await until(async () => await row.count() === 0
     && await page.getByText("instance:i-1:8000", { exact: true }).count() === 1, 9000),
     "and one that answers is listed once");
  await page.close();
}

// A machine for one job, at the account's default cloud or at the other one.
// A machine without a filesystem takes no job that keeps its files on one. The
// page said so only after the job had been queued.
async function jobWithoutAFilesystem() {
  const page = await newPage();
  const machine = (id, has) => ({
    id, name: id, status: "active", ip: "127.0.0.1", region: "r1", provider: "shadeform",
    instance_type: "small", gpu_description: "", hourly_rate_usd: 1, filesystems: [],
    has_filesystem: has, connection_mode: "direct-ssh", connection_state: "connected",
    connection_error: "", restart_asked_at: null, setup_problem: null, saving_files: false,
    launch_id: null, idle: null,
  });
  let fleet = [machine("bare", false)];
  await page.route(`${BASE}/instances`, (route) =>
    route.fulfill({ json: { instances: fleet, clouds_not_answering: [] } }));
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  const templates = page.getByLabel("Template", { exact: true });
  const named = (name) => templates.locator(`option[value="${name}"]`);
  const warning = page.getByText("so this job cannot run");
  await until(async () => /needs a filesystem/.test(await named("script-run").textContent()));
  ok(await named("vllm-serve").textContent() === "Run a model on a GPU (vLLM) · vllm-serve",
     "a job that needs no filesystem is not marked");
  await templates.selectOption("script-run");
  await warning.waitFor();
  const on = page.locator("label", { hasText: /^Run on/ }).locator("select");
  // Not isDisabled(): Playwright 1.62 answers false for every option.
  const taken = () => on.locator('option[value="bare"]').evaluate((option) => option.disabled);
  ok(await taken(),
     "a machine without a filesystem is not offered for a job that needs one");
  await templates.selectOption("vllm-serve");
  ok(await until(async () => (await warning.count()) === 0) &&
     !(await taken()), "but for the others it is");
  await on.selectOption("bare");
  await templates.selectOption("script-run");
  ok(await page.getByText("bare has no filesystem, so this job cannot run there").count() === 1,
     "a machine that was chosen before is named");
  await on.selectOption("");
  fleet = [machine("bare", false), machine("unknown", null)];
  ok(await until(async () => (await warning.count()) === 0, 9000) &&
     await named("script-run").textContent() === "Run a Python script · script-run",
     "what nobody knows is not called missing");
  await page.close();
}

async function jobOnItsOwnMachine() {
  const page = await newPage();
  await smallWorld(page);
  await page.unroute(`${BASE}/preferences`);
  await page.route(`${BASE}/preferences`, async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    json.preferences.providers.default_provider = "gcp";
    return route.fulfill({ response, json });
  });
  const volume = (name, zone, more = {}) => ({
    name, zone, size_gb: 10, status: "READY", attached_to: [], used_by: [], mount_point: "/data",
    list_price_usd_per_month: 1, known_to_manifold: true, ...more });
  await page.route(`${BASE}/volumes`, (route) => route.fulfill({ json: { price_basis: "", volumes: [
    volume("foreign", "x1-a", { known_to_manifold: false }),
    volume("busy", "x2-a", { attached_to: ["box"], used_by: ["box"] }), volume("free", "x2-a")] } }));
  const sent = [];
  await page.route(`${BASE}/tasks`, (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 409, json: { detail: "Not today." } });
  });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.locator("select", { has: page.locator('option[value="gpu-smoke"]') })
    .first().selectOption("gpu-smoke");
  await page.getByLabel("only for this job").check();
  const field = (name) => page.locator("label", { hasText: new RegExp(`^${name}`) }).locator("select");
  const shown = async () => (await Promise.all(["Cloud", "GPU", "(Zone|Region)", "(Data volume|Filesystem)"]
    .map((name) => field(name).inputValue()))).join(" ");
  const shows = async (what) => (await until(async () => (await shown()) === what)) || (await shown());
  const queued = async () => {
    const before = sent.length;
    await page.getByRole("button", { name: /^Queue/ }).click();
    await until(() => sent.length > before);
    const { provider, gpu_type: gpu, region, filesystem } = sent.at(-1) ?? {};
    return [provider, gpu, region, filesystem].join(" ");
  };
  let is = await shows("gcp google x2-a busy");
  ok(is === true, `the default cloud, and the zone that has a volume (${is})`);
  await field("Data volume").selectOption("free");
  is = await queued();
  ok(is === "gcp google x2-a free", `the job is queued for them (${is})`);
  await field("Zone").selectOption("x1-a");
  is = await shows("gcp google x1-a ");
  ok(is === true && await field("Data volume").locator("option:disabled").count() === 1,
     `a volume that Manifold did not make is not used (${is})`);
  const before = sent.length;
  await page.getByRole("button", { name: /^Queue/ }).click();
  ok(await until(async () => await page.getByText("a zone and a data volume").count() === 1)
     && sent.length === before, "and without one nothing is queued");
  await field("Cloud").selectOption("lambda");
  is = await shows("lambda cheap r2 two");
  ok(is === true && await queued() === "lambda cheap r2 two", `the other cloud has its own (${is})`);
  await field("Region").selectOption("r1");
  is = await shows("lambda cheap r1 ");
  ok(is === true, `a region without a filesystem does not keep the one before (${is})`);

  // The cheapest machine is too small for a training, which is refused it.
  await page.route(asks("/instance-types", "gcp"), async (route) => {
    const machine = (price, more = {}) => ({
      description: "", gpu_description: `${price} dollar GPU`, price_usd_per_hour: price,
      specs: { gpus: 1, vcpus: 8, memory_gib: 64 }, regions_with_capacity: null,
      regions_offered: ["x1-a", "x2-a"], ...more });
    const training = new URL(route.request().url()).searchParams.get("template") === "axolotl-finetune";
    return route.fulfill({ json: { large: machine(9),
      google: machine(3, training ? { unsuitable: "google has 16 GB" } : {}) } });
  });
  await field("Cloud").selectOption("gcp");
  is = await shows("gcp google x2-a busy");
  ok(is === true, `a small job gets the cheapest machine (${is})`);
  await page.locator("select", { has: page.locator('option[value="gpu-smoke"]') })
    .first().selectOption("axolotl-finetune");
  is = await shows("gcp large x2-a busy");
  ok(is === true && await field("GPU").locator("option:disabled", { hasText: "not for this job" }).count() === 1,
     `a larger one the cheapest that is large enough (${is})`);
  await page.close();
}

// The box that lets a training stop the server in its way: for a job that needs
// the GPU, on a machine that was chosen, and only for the one job.
async function stopTheServer() {
  const page = await newPage();
  await page.route(`${BASE}/instances`, (route) => route.fulfill({ json: { clouds_not_answering: [], instances: [{
    id: "box-1", name: "box", status: "active", connection_state: "connected", region: "r1",
    instance_type: "gpu_1x_a10", gpu_description: "A10", ip: null, hourly_rate_cents: 100,
  }] } }));
  const sent = [];
  await page.route(`${BASE}/tasks`, (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 202, json: { task: { id: "t1", template: "x" } } });
  });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  const template = page.locator("select", { has: page.locator('option[value="gpu-smoke"]') }).first();
  await template.selectOption("axolotl-finetune");
  await page.locator('[name="config_path"]').fill("c.yaml");
  const box = page.getByLabel(/^Stop a model server there/);
  const runOn = page.locator("label", { hasText: /^Run on/ }).locator("select");
  await runOn.waitFor();
  const before = await box.count();
  await runOn.selectOption("box-1");
  ok(before === 0 && await until(async () => (await box.count()) === 1),
     "a training on a chosen machine may stop the server there");
  const queue = async () => {
    const had = sent.length;
    await page.getByRole("button", { name: /^Queue/ }).click();
    await until(() => sent.length > had);
    return sent.at(-1)?.stop_server;
  };
  await box.check();
  const first = await queue();
  await until(async () => !(await box.isChecked()));
  const second = await queue();
  ok(first === true && second === undefined, `it counts for one job (${first}, then ${second})`);
  await template.selectOption("vllm-serve");
  ok(await until(async () => (await box.count()) === 0), "a server is not offered it");
  await page.close();
}

// What was chosen can end while the form is filled in. It went out all the same, with "first
// free machine" on the page, and the refusal named something that nobody could unselect.
async function chosenAndGone() {
  const page = await newPage();
  const box = (state) => ({
    id: "box-1", name: "box", status: "active", connection_state: state, region: "r1",
    instance_type: "gpu_1x_a10", gpu_description: "A10", ip: null, hourly_rate_cents: 100,
  });
  const job = (id, status) => ({ id, status, template: "gpu-smoke", parameters: {},
    created_at: "2026-12-30T00:00:00+00:00", instance_id: null, started_at: null,
    finished_at: null, exit_code: null, error: null, output_paths: [], auto_manage: false,
    deps: [], depends_on: [] });
  let fleet = [box("connected")];
  let jobs = [job("earlier-1", "running")];
  const sent = [];
  await page.route(`${BASE}/instances`, (route) =>
    route.fulfill({ json: { clouds_not_answering: [], turned_off: [], instances: fleet } }));
  await page.route(`${BASE}/tasks`, (route) => {
    if (route.request().method() !== "POST") return route.fulfill({ json: { tasks: jobs } });
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 202, json: { task: { id: "t1", template: "gpu-smoke" } } });
  });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.getByLabel("Template", { exact: true }).selectOption("gpu-smoke");
  const runOn = page.locator("label", { hasText: /^Run on/ }).locator("select");
  await runOn.selectOption("box-1");
  const after = page.locator("label", { hasText: "earlier-1" }).getByRole("checkbox");
  await after.check();

  fleet = [box("reconnecting")];
  await page.getByText("box is not connected at the moment. The job waits until it is.").waitFor();
  ok(await runOn.inputValue() === "box-1", "a machine that lost its connection stays chosen");
  fleet = [];
  await page.getByText("box is gone. Choose another machine, or the first free one.").waitFor();
  ok(await runOn.inputValue() === "box-1", "and one that has ended is named");
  await runOn.selectOption("");
  ok(await until(async () => (await page.getByText("No machine is connected").count()) === 1),
     "the first free one can be chosen instead");

  jobs = [job("earlier-1", "failed")];
  await page.getByText("would never run. Uncheck it.").waitFor();
  ok(await after.isChecked(), "a job to wait for stays in the list when it has failed");
  // Not uncheck(): the box goes away with it, and that waits to see it empty.
  await after.click();
  ok(await until(async () => (await page.getByText("Uncheck it.").count()) === 0),
     "and can be unchecked");
  await page.getByRole("button", { name: /^Queue/ }).click();
  await until(() => sent.length === 1);
  ok(sent[0] && !sent[0].target_instance_id && !sent[0].depends_on?.length,
     "what the form shows is what is sent");
  await page.close();
}

// An agent's launch had limits that the lists of the card do not have. "None" stood
// there, Save kept the three hours, and the other limit could not be changed at all.
async function limitsOfAMachine() {
  const page = await newPage();
  const box = {
    id: "box-1", name: "box", status: "active", connection_state: "connected", region: "r1",
    instance_type: "gpu_1x_a10", gpu_description: "A10", ip: null, hourly_rate_cents: 100,
    hourly_rate_usd: 1, provider: "lambda", filesystems: [], connection_mode: "direct-ssh",
    launch_id: "l1", activity: null, idle: { idle_seconds: 0, timeout_seconds: 2700, keep_alive: false },
    max_lifetime_seconds: 10800, ceiling_seconds_remaining: 9000, ceiling_deferred_by: null,
    max_active_seconds: 5400, active_seconds_remaining: 4000,
  };
  await page.route(`${BASE}/instances`, (route) =>
    route.fulfill({ json: { clouds_not_answering: [], turned_off: [], instances: [box] } }));
  const sent = [];
  let refuse = false;
  await page.route(/\/instances\/box-1\/(idle-timeout|max-lifetime|max-active)$/, (route) => {
    const [name] = route.request().url().split("/").slice(-1);
    sent.push([name, ...Object.values(route.request().postDataJSON())]);
    return refuse
      ? route.fulfill({ status: 409, json: { detail: "Not changed: it would end at once." } })
      : route.fulfill({ json: {} });
  });
  await page.setViewportSize({ width: 560, height: 900 });
  await page.goto(BASE, { waitUntil: "domcontentloaded" });
  const card = page.locator("div.rounded-xl", { has: page.getByRole("heading", { name: "box", exact: true }) });
  await card.getByRole("button", { name: "Browse" }).waitFor();
  const pressable = [];
  for (const name of ["Terminal", "Chat", "Files", "Browse", "Terminate"])
    pressable.push(await card.getByRole("button", { name, exact: true }).click({ trial: true })
      .then(() => "", () => name));
  ok(!pressable.join(""), `in a narrow window every button of a machine can be pressed (${pressable.join(" ")})`);

  const shown = [];
  for (const what of ["the idle timeout", "the time limit", "the time limit from when it is ready"]) {
    await card.getByRole("button", { name: `Change ${what}`, exact: true }).click();
    shown.push(await card.locator("form select").evaluate((s) => s.options[s.selectedIndex].text));
    await card.locator("form").getByRole("button", { name: "Cancel" }).click();
  }
  ok(String(shown) === "45m,3 hours,1h 30m", `what is set is what the list shows (${shown})`);

  await card.getByRole("button", { name: "Change the time limit from when it is ready", exact: true }).click();
  await card.locator("form select").selectOption("");
  await card.locator("form").getByRole("button", { name: "Save" }).click();
  await until(async () => (await card.locator("form").count()) === 0);
  refuse = true;
  await card.getByRole("button", { name: "Change the time limit", exact: true }).click();
  await card.locator("form select").selectOption("7200");
  await card.locator("form").getByRole("button", { name: "Save" }).click();
  await card.getByText("Not changed: it would end at once.").waitFor();
  ok(JSON.stringify(sent) === JSON.stringify([["max-active", null], ["max-lifetime", 7200]]),
     `each limit is changed by itself (${JSON.stringify(sent)})`);
  ok(await card.locator("form select").inputValue() === "7200", "and after a refusal the form stays open");
  await page.close();
}

// Google asks more in some regions: the form shows the price of the chosen one.
async function regionalPrice() {
  const page = await newPage();
  await openForm(page);
  await page.getByRole("button", { name: "Google Cloud", exact: true }).click();
  const form = page.locator("form", { has: page.getByRole("button", { name: "Google Cloud", exact: true }) });
  const [gpu, region] = [0, 1].map((i) => form.locator("select").nth(i));
  await until(async () => (await region.inputValue()).startsWith("us-central1"));
  const price = async () => (await gpu.locator("option:checked").innerText()).split("/hr")[0].trim();
  await gpu.selectOption("g2-standard-4");
  const home = await price();
  await region.selectOption("europe-west4-a");
  ok(home === "$0.71" && await until(async () => (await price()) === "$0.74") &&
     await form.getByText("Google names no price").count() === 0,
     `the price follows the zone (${home}, then ${await price()})`);
  await gpu.selectOption("a2-highgpu-1g");
  ok(await until(async () => (await form.getByText(
       /Google names no price for this GPU in europe-west4: the one shown is for us-central1/).count()) === 1),
     "and where Google names none the form says whose price it shows");
  await page.close();
}

// A data volume is made where the machine is launched: most jobs need one, and
// none can be attached later. It costs money, so its price stands there.
async function volumeOnTheSpot() {
  const page = await newPage();
  let running = false;
  await page.route(`${BASE}/volumes`, (route) => {
    if (route.request().method() === "GET")
      return route.fulfill({ json: { price_basis: "", list_price_usd_per_gb_month: 0.1,
        volumes: running ? [{ ...volume(made.at(-1)), attached_to: ["box-1"], used_by: ["t4-1"] }] : [] } });
    made.push(route.request().postDataJSON());
    if (made.length === 1) return route.fulfill({ status: 409, json: { detail: "Google said no." } });
    return route.fulfill({ status: 201, json: volume(made.at(-1)) });
  });
  const volume = ({ name, zone, size_gb }) => ({ name, zone, size_gb, status: "READY", attached_to: [], used_by: [],
    mount_point: `/lambda/nfs/${name}`, list_price_usd_per_month: 5, known_to_manifold: true });
  await page.route(new RegExp(`^${BASE}/gcp/quota`), async (route) => {
    const response = await route.fetch();
    const json = await response.json();
    if (running) for (const q of json.quotas) q.usage = q.limit;
    return route.fulfill({ response, json });
  });
  const made = [];
  const launched = [];
  await page.route(`${BASE}/instances`, (route) => {
    if (route.request().method() !== "POST")
      return running ? route.fulfill({ json: { clouds_not_answering: [], turned_off: [], instances: [{
        id: "box-1", name: "box", status: "booting", connection_state: "disconnected", region: "us-central1-a",
        instance_type: "n1-standard-4-t4", gpu_description: "T4", ip: null, hourly_rate_cents: 54, hourly_rate_usd: 0.54,
        provider: "gcp", filesystems: [], connection_mode: "direct-ssh", launch_id: "l1", activity: null, idle: null,
        max_lifetime_seconds: null, ceiling_seconds_remaining: null, ceiling_deferred_by: null,
        max_active_seconds: null, active_seconds_remaining: null }] } }) : route.fallback();
    launched.push(route.request().postDataJSON());
    return route.fulfill({ status: 409, json: { detail: "Not today." } });
  });
  await openForm(page);
  await page.getByRole("button", { name: "Google Cloud", exact: true }).click();
  const form = page.locator("form", { has: page.getByRole("button", { name: "Google Cloud", exact: true }) });
  const region = form.locator("select").nth(1);
  await until(async () => (await region.inputValue()).startsWith("us-central1"));
  const zone = await region.inputValue();
  const size = form.getByLabel("Size of the data volume in GiB");
  await size.fill("50");
  ok(await until(async () => await form.getByText("It costs about $5.00 a month").count() === 1),
     "what a new data volume costs stands beside its button");
  await size.press("Enter");
  await form.getByText("Google said no.").waitFor();
  ok(made.length === 1 && launched.length === 0, "Enter in its size makes the volume and launches nothing");
  await form.getByRole("button", { name: `Create a data volume in ${zone}` }).click();
  const storage = form.locator("select").nth(2);
  ok(await until(async () => (await storage.inputValue()) === `manifold-${zone}`) &&
     await region.isDisabled() && await size.count() === 0 &&
     JSON.stringify(made.at(-1)) === JSON.stringify({ name: `manifold-${zone}`, zone, size_gb: 50 }),
     `and it is chosen for the machine (${await storage.inputValue()})`);
  // The quota is a question of its own, and can come after the volume.
  ok(await until(async () => await form.getByText("Your project’s quota has room for this.").count() === 1, 10000) &&
     await form.getByText("GPUS_ALL_REGIONS").count() === 0,
     "the quota is named as Google's console names it");

  // Launched: the form went on saying that there is room and a free volume.
  running = true;
  ok(await until(async () => await form.getByText("Your project’s quota has no room for this.").count() === 1 &&
       await form.getByText(`manifold-${zone} is in use by t4-1`).count() === 1, 10000),
     "when a machine comes, the quota and the volumes are asked for again");
  await page.close();
}

// A preset fills in the parsers of its model. With those of another one the
// answers of a server can be empty, so they go when another model is typed.
async function presetOfAModel() {
  const page = await newPage();
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.locator("select", { has: page.locator('option[value="vllm-serve"]') })
    .first().selectOption("vllm-serve");
  const field = (name) => page.locator(`[name="${name}"]`);
  const shown = async () => (await Promise.all(["tensor_parallel", "tool_call_parser", "reasoning_parser"]
    .map((name) => field(name).inputValue()))).join(" ");
  const shows = async (what) => (await until(async () => (await shown()) === what)) || (await shown());
  await page.getByRole("button", { name: /^8x 80 GB/ }).click();
  const preset = page.getByRole("button", { name: /^Qwen3.8 Flash Next/ });
  await preset.click();
  let is = await shows("8 qwen3_coder qwen3");
  ok(is === true, `a preset fills in what its model needs (${is})`);
  await field("model_id").fill("Qwen/Qwen2.5-7B-Instruct");
  is = await shows("1 hermes ");
  ok(is === true, `another model does not keep it (${is})`);
  const more = page.getByText(/^More options/);
  await preset.click();
  is = await shows("8 qwen3_coder qwen3");
  ok(is === true && await until(async () => /\d set/.test(await more.innerText())),
     `a preset that is clicked again is filled in again, and counted while it is folded (${is}, ${await more.innerText()})`);
  await field("model_id").fill("Qwen/Qwen2.5-7B-Instruct");
  await more.click();
  await field("tool_call_parser").fill("mistral");
  await field("model_id").fill("Qwen/Qwen3.8-Flash-Next-FP8");
  is = await shows("8 mistral qwen3");
  ok(is === true, `the first one gets it back, but for what was changed by hand (${is})`);
  // With a machine to run on the page asks about the model.
  await page.getByLabel("only for this job").check();
  await field("model_id").fill("openai/gpt-oss-20b");
  await page.getByRole("button", { name: "need openai_gptoss here" }).click();
  is = await shows("1 mistral openai_gptoss");
  ok(is === true && await page.getByRole("button", { name: "need openai here" }).count() === 1,
     `for a typed model its parsers are offered, and nothing is filled in unasked (${is})`);
  // The answer about a model moved the field to the top of the form, away from
  // whoever was typing in it.
  const fit = await hold(page, (url) => url.pathname === "/estimate/model-fit");
  await field("model_id").fill("openai/gpt-oss-120b");
  await until(() => fit.asked() > 0);
  await field("tool_call_parser").fill("");
  await page.keyboard.type("llama3");
  fit.open();
  await page.getByRole("button", { name: "need openai here" }).waitFor();
  await page.keyboard.type("_json");
  ok(await field("tool_call_parser").inputValue() === "llama3_json",
     `an answer about the model does not take the field away from somebody who types (${await field("tool_call_parser").inputValue()})`);
  await page.route(`${BASE}/tasks`, (route) => route.request().method() === "POST"
    ? route.fulfill({ status: 202, json: { task: { id: "t1", template: "vllm-serve" },
                                          advice: "This job was queued without a parser." } })
    : route.fallback());
  await page.getByLabel("On a machine that is running").check();
  await page.getByRole("button", { name: /^Queue/ }).click();
  ok(await until(async () => await page.getByText(
       "Queued “Run a model on a GPU (vLLM)” (t1). This job was queued without a parser.").count() === 1),
     "and what a queued server lacks is said");
  await page.close();
}

// The answer to a launch gets lost, and somebody presses Launch again.
async function launchedTwice() {
  const page = await newPage();
  const names = [], keys = [];
  // Until the list of keys is there, nobody can say which one the launch gets.
  const list = await hold(page, (url) => url.pathname === "/ssh-keys");
  await page.route(`${BASE}/instances`, (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    names.push(route.request().headers()["idempotency-key"]);
    keys.push(route.request().postDataJSON().ssh_key_name);
    return names.length === 1 ? route.abort()
      : route.fulfill({ status: 409, json: { detail: `refused ${names.length}` } });
  });
  await openForm(page);
  const launch = page.getByRole("button", { name: "Launch", exact: true });
  await until(() => launch.isEnabled());
  await launch.click();
  ok(await until(async () => await page.getByText("look before you try again").count() > 0),
     "a launch without an answer says that it may have happened");
  list.open({ json: { ssh_keys: ["first", "mine"], default: "mine", opens: { first: true, mine: true } } });
  await page.getByText("More options").first().click();
  const key = page.getByLabel("SSH key");
  await key.locator("option", { hasText: "first" }).waitFor({ state: "attached" });
  ok(await key.inputValue() === "mine", "the key that a launch gets by itself is the one shown");
  for (const nr of [2, 3]) {
    if (nr === 3) await key.selectOption("first");
    await launch.click();
    await until(async () => await page.getByText(`refused ${nr}`).count() > 0);
  }
  ok(/^[0-9a-f]{32}$/.test(names[0]) && names[1] === names[0],
     "pressed again it goes out under the same name, so it is not bought twice");
  ok(names.length === 3 && names[2] !== names[1], "after an answer it is a new launch");
  ok(keys.map(String).join() === "undefined,undefined,first", `and only a key that somebody chose is named (${keys})`);
  await page.close();
}

// What somebody is using does not go away or change while an answer is on its way.
async function inUseMeanwhile() {
  const page = await newPage();
  const row = (key) => ({ json: { mock: true, breakdown: [{ key, usd: 5, count: 1 }] } });
  const breakdown = (by) => (url) =>
    url.pathname === "/spend/breakdown" && url.searchParams.get("by") === by;
  await page.route(breakdown("instance_type"), (route) => route.fulfill(row("a machine")));
  const people = await hold(page, breakdown("created_by"));
  await page.goto(`${BASE}/history/`, { waitUntil: "domcontentloaded" });
  await page.getByText("a machine", { exact: true }).waitFor();
  const byWho = page.getByRole("button", { name: "by who", exact: true });
  await byWho.click();
  await until(() => people.asked() > 0);
  ok(await byWho.isVisible() && !(await page.getByText("a machine", { exact: true }).count()),
     "the choice of what the spend is grouped by stays while it loads, without the old rows");
  people.open(row("a person"));
  await page.getByText("a person", { exact: true }).waitFor();

  const { preferences } = await (await page.request.get(`${BASE}/preferences`)).json();
  const sent = [];
  let answer;
  const answered = new Promise((r) => (answer = r));
  await page.route(`${BASE}/preferences`, async (route) => {
    if (route.request().method() !== "PUT") return route.fallback();
    const patch = route.request().postDataJSON();
    sent.push(patch);
    if (sent.length === 1) await answered;
    for (const [part, values] of Object.entries(patch)) Object.assign(preferences[part], values);
    await route.fulfill({ json: { preferences } });
  });
  await page.goto(`${BASE}/settings/?tab=all`, { waitUntil: "domcontentloaded" });
  await page.getByLabel("runs a job").click();
  await until(() => sent.length === 1);
  const folder = page.getByLabel("Mirror folder");
  await folder.fill("/Users/me/notes");
  answer();
  await sleep(500);
  ok(await folder.inputValue() === "/Users/me/notes" && sent.length === 1,
     "a folder that is being typed is not overwritten by the answer to another change");
  await folder.press("Enter");
  await until(() => sent.length === 2);
  await folder.blur();
  await sleep(300);
  ok(sent.length === 2 && sent[1].worklog.mirror_dir === "/Users/me/notes",
     `and it is saved once (${sent.length - 1})`);
  await page.close();
}

const checks = [inUseMeanwhile, launchedTwice, presetOfAModel, deployWizard, deployedModel, modelOnAVolume, codeFromTheRepo, jobOnItsOwnMachine, jobWithoutAFilesystem, launchForm, launchChoices, regionalPrice, volumeOnTheSpot, stopTheServer, chosenAndGone, limitsOfAMachine, capacityWatch, silentGoogle, hardwareGuide, storageFiles, modelFit, jobPreview];
await Promise.all(checks.map((check) =>
  check().catch((e) => ok(false, `${check.name}: ${e.message.split("\n")[0]}`))));
await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} check(s) failed`);
  process.exit(1);
}
console.log("\nall good");
