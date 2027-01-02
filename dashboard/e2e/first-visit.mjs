// What does somebody see who has just installed Manifold?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/first-visit.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
//
// The page is told that this is a new install in real mode. "Skip for now" was
// saved and never read, so the welcome came back at every visit. The command
// for the demo was black on black, and the packaged app cannot run it. A limit
// written "4,00" was saved as 0. A field that must be filled was behind the menu.
import { chromium } from "playwright";
import { unreadable } from "./support/contrast.mjs";
import { visit } from "./support/visit.mjs";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const DEMO = '"/Applications/Manifold.app/Contents/Resources/backend/manifold-backend" --demo';

// The backend's part of the demo button.
const demoBackend = async (page, status) => {
  const demo = { url: "http://127.0.0.1:50123", asked: [], refuse: null, slow: null };
  await page.route(`${BASE}/demo`, async (route) => {
    demo.asked.push(route.request().method());
    await demo.slow;
    if (demo.refuse) return route.fulfill({ status: 409, json: { detail: demo.refuse } });
    status.demo_url = route.request().method() === "POST" ? demo.url : null;
    return route.fulfill({ json: { demo_url: status.demo_url } });
  });
  return demo;
};

// A new install: no cloud, no launches, its own saved settings.
const install = async (status) => {
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  const real = await (await fetch(`${BASE}/settings/status`)).json();
  const settings = await (await fetch(`${BASE}/preferences`)).json();
  const saved = settings.preferences;
  saved.onboarding = { completed: false, dismissed_at: "" };
  const sent = [];
  await page.route(`${BASE}/settings/status`, (route) => route.fulfill({ json: {
    ...real, mock: false, lambda_configured: false, gcp_configured: false,
    shadeform_configured: false, ...status } }));
  await page.route(`${BASE}/launches`, (route) => route.fulfill({ json: { launches: [] } }));
  await page.route(`${BASE}/preferences`, (route) => {
    if (route.request().method() === "PUT") {
      const patch = route.request().postDataJSON();
      sent.push(patch);
      for (const [name, values] of Object.entries(patch)) Object.assign(saved[name], values);
    }
    return route.fulfill({ json: settings });
  });
  await page.goto(`${BASE}/`, { waitUntil: "domcontentloaded" });
  return { page, sent, welcome: page.getByText("Manifold setup") };
};

{
  const status = { demo: false, demo_command: DEMO, demo_url: null };
  const { page, sent, welcome } = await install(status);
  await welcome.waitFor();
  const demo = await demoBackend(page, status);
  const open = page.getByRole("button", { name: "Open the demo" });
  ok(await open.count() === 1 && await page.getByText("--demo").count() === 0 &&
     await page.getByText("uv run").count() === 0,
     "the packaged app has a button for the demo, and no command to paste");
  demo.refuse = "The demo did not start. no room on the disk";
  await open.click();
  ok(await page.getByText(demo.refuse).waitFor().then(() => true, () => false),
     "when it does not start, the page says why");
  demo.refuse = null;
  let answer;
  demo.slow = new Promise((resolve) => { answer = resolve; });
  await open.click();
  const starting = page.getByRole("button", { name: "Opening the demo..." });
  await starting.waitFor();
  ok(await starting.isDisabled() && await page.getByText("did not start").count() === 0,
     "while it starts, the button says so and cannot be pressed again");
  answer();
  await page.getByText(`The demo runs at ${demo.url}`).waitFor();
  const low = await unreadable(welcome.locator("xpath=../.."));
  ok(low.length === 0, `and one can read it, like the rest of the welcome (${low.join("; ")})`);

  await page.getByRole("button", { name: "Skip for now" }).click();
  await welcome.waitFor({ state: "detached" });
  ok(Boolean(sent[0]?.onboarding?.dismissed_at), "skipping is saved");
  const read = page.waitForResponse((r) => r.url() === `${BASE}/settings/status`);
  await page.reload({ waitUntil: "domcontentloaded" });
  await read;
  await page.getByText("No cloud is set up yet:").waitFor();
  await page.waitForTimeout(500);
  ok(await welcome.count() === 0, "and the welcome does not come back");

  // It still runs, and the welcome is gone.
  await page.goto(`${BASE}/settings`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "End the demo" }).click();
  await open.waitFor();
  ok(demo.asked.join() === "POST,POST,DELETE" && status.demo_url === null,
     `Settings ends it (${demo.asked.join()})`);
  // It ended by itself, or was started in another window. The page has read by now
  // that it ended: the same address twice in a row says nothing new.
  await page.waitForResponse((r) => r.url() === `${BASE}/settings/status`);
  status.demo_url = demo.url;
  ok(await page.getByRole("button", { name: "End the demo" }).waitFor().then(() => true, () => false),
     "and shows what the backend says about it later");
  await page.close();
}
{
  const { page } = await install({ mock: true, demo: true, demo_of_the_app: true, demo_command: DEMO });
  await page.getByText("This is the demo").waitFor();
  ok(await page.getByText("It ends when you quit Manifold").count() === 1 &&
     await page.getByText("Ctrl+C").count() === 0,
     "the demo that the app started says how it ends");
  await page.goto(`${BASE}/settings`, { waitUntil: "domcontentloaded" });
  await page.getByText("This is the demo").waitFor();
  ok(await page.getByRole("button", { name: "Open the demo" }).count() === 0,
     "and offers no demo of its own");
  await page.close();
}
{
  const { page, sent } = await install({ demo: false, demo_command: null });
  ok(await page.getByText("uv run uvicorn").waitFor().then(() => true, () => false),
     "a checkout is told how to start mock mode");
  await page.getByRole("button", { name: "Connect a cloud" }).click();
  await page.getByRole("button", { name: "I will add it later" }).click();
  await page.getByLabel("Most to spend per hour").fill("4,00");
  await page.getByRole("button", { name: "Save limits" }).click();
  ok(await page.getByText("written like 4.00").count() === 1 && sent.length === 0,
     `an hourly limit that is no number is not saved (${JSON.stringify(sent)})`);
  await page.getByLabel("Most to spend per hour").fill("6.50");
  await page.getByLabel("Monthly budget").fill("");
  await page.getByRole("button", { name: "Save limits" }).click();
  ok(await page.getByText("or 0 for none").count() >= 1 && sent.length === 0,
     "nor is an empty budget");
  await page.getByLabel("Monthly budget").fill("0");
  await page.getByRole("button", { name: "Save limits" }).click();
  await page.getByText("Your limits are saved").waitFor();
  ok(sent[0]?.guardrails?.max_hourly_spend_usd === 6.5 &&
     sent[0]?.guardrails?.monthly_budget_usd === 0, "what is a number is saved as written");
  ok(await page.getByText("add a cloud key under Settings").count() === 1,
     "without a key it does not say that one can launch now");
  await page.close();
}
{
  // With a key, step by step. The guide was gone a few seconds after the key was
  // saved, before the limits were set. The launch form behind it had asked for
  // the machines and the SSH keys before there was a key, and never again.
  const status = { demo: false, demo_command: null };
  const { page, sent, welcome } = await install(status);
  const missing = "Lambda API: No Lambda API key configured.";
  await page.route((url) => ["/instance-types", "/filesystems", "/ssh-keys"].includes(url.pathname),
    (route) => status.lambda_configured ? route.fallback()
      : route.fulfill({ status: 503, json: { detail: missing } }));
  await page.route(`${BASE}/settings/lambda-key`, (route) => {
    status.lambda_configured = true;
    return route.fulfill({ json: { valid: true, instance_types_visible: 2, applied_live: true,
                                   new_default: null } });
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Connect a cloud" }).click();
  await page.getByText("Lambda AI is not set up here yet.").waitFor();
  ok(await page.getByText(missing).count() === 0, "a cloud that is not set up is no error");
  await page.getByPlaceholder("paste your Lambda Cloud API key").fill("secret_of_the_check");
  await page.getByRole("button", { name: "Validate and save" }).click();
  await page.getByText("The key works and is in use.").waitFor();
  await page.getByRole("button", { name: "Continue" }).click();
  await page.getByText("Set your limits").waitFor();
  ok(await page.getByText("No cloud is set up yet:").waitFor({ state: "detached" })
       .then(() => true, () => false), "once the key is saved, the page does not say that there is none");
  await page.waitForTimeout(500);
  ok(await page.getByText("Set your limits").count() === 1, "and the guide goes on to the limits");
  const form = page.locator("form", { hasText: "Which GPU do I need?" });
  ok(await form.waitFor().then(() => true, () => false),
     "the launch form behind it finds the machines by itself");
  const keys = (await (await fetch(`${BASE}/ssh-keys`)).json()).ssh_keys;
  ok(await form.locator(`option[value="${keys[0]}"]`).waitFor({ state: "attached" })
       .then(() => true, () => false), "and the SSH keys");
  await page.getByRole("button", { name: "Save limits" }).click();
  await page.getByText("You are set up").waitFor();
  await page.getByRole("button", { name: "Start using Manifold" }).click();
  await welcome.waitFor({ state: "detached" });
  ok(sent.at(-1)?.onboarding?.completed === true, "at its end it counts as completed");
  await page.close();
}
{
  // A project that Manifold cannot log in to yet. The last page said to add a key.
  const { page } = await install({ demo: false, demo_command: null });
  await page.route(`${BASE}/settings/gcp-config`, (route) => route.fulfill({ json: {
    valid: true, applied_live: true, problem: "This computer is not signed in to Google.", new_default: null } }));
  await page.getByRole("button", { name: "Connect a cloud" }).click();
  await page.getByText("Whose GPUs do you rent?").locator("xpath=..")
    .getByRole("button", { name: "Google Cloud" }).click();
  await page.getByPlaceholder("Project ID").fill("crop-models");
  await page.getByRole("button", { name: "Save project" }).click();
  await page.getByRole("button", { name: "Go on without it for now" }).click();
  await page.getByRole("button", { name: "Save limits" }).click();
  await page.getByText("Your limits are saved").waitFor();
  ok(await page.getByText("Your Google project is saved, but").count() === 1 &&
     await page.getByText("add a cloud key").count() === 0,
     "a project without a login: the guide's last page knows that it is saved");
  await page.close();
}
{
  // A second cloud, connected where one launches. Its missing key stood there as
  // an error, with "Try again" below it (Phase 530).
  const status = { demo: false, demo_command: null, lambda_configured: true };
  const { page } = await install(status);
  let asked = 0;
  page.on("request", (r) => { asked += /instance-types\?provider=shadeform/.test(r.url()); });
  await page.route(`${BASE}/settings/shadeform-key`, (route) => {
    status.shadeform_configured = true;
    return route.fulfill({ json: { valid: true, applied_live: true, new_default: null } });
  });
  const tab = page.getByRole("button", { name: "Shadeform", exact: true });
  await visit(page, `${BASE}/`, "/instance-types");
  await tab.click();
  await page.getByRole("button", { name: "Connect Shadeform" }).click();
  await page.waitForTimeout(500);
  ok(asked === 0 && await page.getByRole("button", { name: "Try again" }).count() === 0,
     "a cloud without a key is not asked, and can be connected in the launch form");
  await page.getByPlaceholder("paste your Shadeform API key").fill("key_of_the_check");
  await page.getByRole("button", { name: "Validate and save" }).click();
  await page.locator("form", { hasText: "Which GPU do I need?" }).waitFor();
  for (let i = 0; i < 40 && !asked; i++) await page.waitForTimeout(100);
  ok(asked > 0 && await tab.getAttribute("aria-pressed") === "true",
     "then its machines are there, and it stays chosen");
  await page.close();
}
{
  // Somebody with Google Cloud alone. The guide knew Lambda only, the form
  // under Settings had no word about the login that it needs, and launches
  // went on going to Lambda.
  const status = { demo: false, demo_command: null };
  const { page, welcome } = await install(status);
  const missing = "Lambda API: No Lambda API key configured.";
  let atLambda = 0;
  await page.route((url) => ["/filesystems", "/ssh-keys"].includes(url.pathname) ||
      ["/instance-types", "/regions", "/model-presets/machines"].includes(url.pathname) &&
      !url.search.includes("gcp"),
    (route) => { atLambda += 1; return route.fulfill({ status: 503, json: { detail: missing } }); });
  const settings = await (await fetch(`${BASE}/preferences`)).json();
  settings.preferences.onboarding = { completed: false, dismissed_at: "" };
  await page.route(`${BASE}/preferences`, (route) => route.fulfill({ json: settings }));
  const login = "This computer is not signed in to Google. Run `gcloud auth application-default login`";
  let problem = login;
  const projects = [];
  await page.route(`${BASE}/settings/gcp-config`, (route) => {
    projects.push(route.request().postDataJSON().project_id);
    status.gcp_configured = true;
    settings.preferences.providers.default_provider = "gcp";
    return route.fulfill({ json: { valid: true, applied_live: true, problem,
                                   new_default: projects.length === 1 ? "gcp" : null } });
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Connect a cloud" }).click();
  await welcome.locator("xpath=../..").getByRole("button", { name: "Google Cloud" }).click();
  ok(await page.getByText("gcloud auth application-default login").waitFor()
       .then(() => true, () => false) &&
     await page.getByPlaceholder("paste your Lambda Cloud API key").count() === 0,
     "the guide knows Google, and says which login it uses");
  await page.getByPlaceholder("Project ID").fill("crop-models");
  await page.getByRole("button", { name: "Save project" }).click();
  ok(await page.getByText(`Saved, but it does not work yet. ${login}`).waitFor()
       .then(() => true, () => false) &&
     await page.getByRole("button", { name: "Continue" }).count() === 0,
     "a login that is missing is said at once");
  problem = "Google knows no project 'crop-models' (see https://console.cloud.google.com/cloud-resource-manager).";
  await page.getByRole("button", { name: "Save project" }).click();
  const list = page.getByRole("link", { name: /cloud-resource-manager$/ }).first();
  ok(await list.waitFor().then(() => true, () => false) &&
     await list.getAttribute("href") === "https://console.cloud.google.com/cloud-resource-manager" &&
     await list.getAttribute("target") === "_blank",
     "an address in a message is a link, without the bracket and the point behind it");
  problem = null;
  await page.getByRole("button", { name: "Save project" }).click();
  await page.getByText("Saved. Google let Manifold in.").waitFor();
  ok(projects.join() === "crop-models,crop-models,crop-models", `and the same again asks again (${projects})`);
  await page.waitForTimeout(500);     // the link turns into a button, slowly
  const low = await unreadable(welcome.locator("xpath=../.."));
  ok(low.length === 0, `one can read all of it (${low.join("; ")})`);
  await page.getByRole("button", { name: "Continue" }).click();
  await page.getByText("Set your limits").waitFor();
  ok(await page.locator("form", { hasText: "Which GPU do I need?" })
       .locator("option", { hasText: "L4" }).first()
       .waitFor({ state: "attached", timeout: 5000 }).then(() => true, () => false),
     "the launch form behind it is at Google by itself");
  ok(await page.locator("form", { hasText: "Which GPU do I need?" }).getByText("SSH key").count() === 0,
     "and does not ask for an SSH key of Lambda");
  await page.getByRole("button", { name: "Save limits" }).click();
  await page.getByRole("button", { name: "Start using Manifold" }).click();
  await welcome.waitFor({ state: "detached" });

  // The pages went on asking Lambda, and showed its missing key as an error.
  const main = page.locator("main");
  for (const [path, said] of [
    ["", "Capacity watches work with Lambda AI, which is not set up here"],
    ["jobs", "Estimated cost"],
    ["storage", "one can browse here come from Lambda AI, which is not set up here"],
  ]) {
    atLambda = 0;
    await page.goto(`${BASE}/${path}`, { waitUntil: "domcontentloaded" });
    if (path === "jobs") await main.getByRole("button", { name: "Check that the GPU works", exact: true }).click();
    await main.getByText(said).waitFor();
    await page.waitForTimeout(700);
    ok(await main.getByText("No Lambda API key").count() === 0 && atLambda === 0,
       `/${path} works without Lambda, and does not ask it (${atLambda})`);
  }
  atLambda = 0;
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await main.getByLabel("Template", { exact: true }).selectOption("vllm-serve");
  await main.getByText("Prices at Google Cloud.").waitFor();
  ok(atLambda === 0, `the models to start with have the prices of the cloud that is set up (${atLambda})`);
  await page.goto(`${BASE}/`, { waitUntil: "domcontentloaded" });
  await main.getByText("A new workspace is launched at Lambda AI").waitFor();
  ok(await page.getByRole("button", { name: "+ Launch Workspace" }).count() === 0,
     "nor is a form offered that could launch nothing");
  atLambda = 0;
  await page.goto(`${BASE}/models`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: /Deploy Any Model/ }).first().click();
  await page.getByRole("button", { name: "Find machines that fit" }).waitFor();
  await page.waitForTimeout(700);
  ok(atLambda === 0, `nor does a deployment ask Lambda (${atLambda})`);
  await page.close();
}
{
  const { page, welcome } = await install({ mock: true, demo: true, demo_command: DEMO });
  await page.getByText("This is the demo:").waitFor();
  ok(await welcome.count() === 0, "the demo says that it is one, and has no welcome");
  await page.goto(`${BASE}/settings`, { waitUntil: "domcontentloaded" });
  ok(await page.getByText("what you save here is deleted with it").waitFor()
       .then(() => true, () => false), "and that a key saved in it is lost");

  // The first job, without the model it needs. The browser goes to the empty
  // field, which was behind the menu bar. And the page began with an error,
  // about a config that nobody had asked for yet.
  const refused = [];
  page.on("response", (r) => r.status() >= 400 && refused.push(r.url().replace(BASE, "")));
  await visit(page, `${BASE}/jobs`, "/templates");
  const template = page.locator("select").first();
  ok(await template.inputValue() === "", "nothing is chosen for somebody who has not said what they want");
  await page.getByRole("button", { name: /^Teach a language model with your data/ }).click();
  ok(await template.inputValue() === "axolotl-finetune", "a job is chosen by what it is for");
  ok(await page.getByText("is shown here once").count() === 0, "the script of a job is folded away");
  await page.getByRole("button", { name: "Show what will run" }).click();
  await page.getByText("is shown here once this is filled in: Training config file").waitFor();
  await page.waitForTimeout(600);
  ok(refused.length === 0, `the job form says what the config still needs (${refused})`);
  const named = (name) => page.locator(`[name="${name}"]`);
  const comes = (what, given) => page.waitForFunction(what, given, { timeout: 10000 }).then(() => true, () => false);
  // A copy of a job could never be saved: it had the filesystem's path in it (Phase 657).
  await named("config_path").fill("mine.yaml");
  await page.getByRole("button", { name: "Make my own copy" }).click();
  const editor = page.getByLabel("YAML Template Editor");
  await editor.waitFor();
  const copied = await editor.inputValue();
  ok(copied.includes("\nname: my-axolotl-finetune\n") && copied.includes("default: mine.yaml"),
     "a job of one's own begins as a copy of this one, with what was filled in");
  ok(await comes(() => document.querySelector('[aria-label="YAML Template Editor"]').getBoundingClientRect().top < innerHeight - 100),
     "and the editor for it comes into view");
  await page.getByRole("button", { name: "Save template" }).click();
  await page.getByText("Saved as my-axolotl-finetune.").waitFor();
  await page.getByRole("button", { name: "Fill it in" }).click();
  ok(await comes(() => document.querySelector("select").value === "my-axolotl-finetune"),
     "it can be saved, and its form is one click away");
  ok(await comes(() => document.querySelector('[name="config_path"]')?.value === "mine.yaml"),
     "with the values of before as its defaults");
  await fetch(`${BASE}/templates/custom/my-axolotl-finetune`, { method: "DELETE" });
  await template.locator('option[value="vllm-serve"]').waitFor({ state: "attached" });
  await template.selectOption("vllm-serve");
  await named("model_id").waitFor();
  ok(!await named("max_context").isVisible(), "what a model can run without is folded away");
  await page.getByRole("button", { name: "Queue job" }).click();
  await page.waitForTimeout(500);
  const [top, bar] = await page.evaluate(() => [
    document.activeElement.tagName === "INPUT"
      ? document.activeElement.getBoundingClientRect().top : -1,
    document.querySelector("header, nav").getBoundingClientRect().bottom]);
  ok(top >= bar, `a job without its model: the empty field is in view (${top} >= ${bar})`);
  await named("model_id").fill("org/model");
  ok(await page.locator("pre").getByText("org/model").first().waitFor().then(() => true, () => false),
     "and with it the config is there, still open for the next job");

  // Which values a parameter takes was found out by the job's own script, on a
  // machine that had been launched for it.
  await template.selectOption("llm-synthesize");
  const format = named("output_format"), share = named("holdout_pct"), limit = named("limit");
  await share.waitFor();
  ok(await share.isVisible() && !await format.isVisible(),
     "how many rows are held back is asked in front: after the training it is too late");
  await page.getByText(/^More options/).click();
  ok((await format.locator("option").allTextContents()).join() === "records,alpaca",
     "a parameter with two values is a choice of two");
  await named("input_path").fill("rows.csv");
  await named("instruction").fill("Summarize");
  await format.selectOption("alpaca");
  ok(await page.locator("pre").getByText("alpaca").first().waitFor().then(() => true, () => false),
     "and what is chosen is in the config");
  await share.fill("60");
  ok(await page.getByText("'holdout_pct' takes 0 to 50, not 60").waitFor().then(() => true, () => false) &&
     await page.getByText("holdout_pct, 0 to 50").count() === 1 &&
     await share.evaluate((e) => !e.checkValidity()),
     "a number outside of its range is refused, and the range stands there");
  await share.fill("10");
  await limit.fill("-1");
  await page.getByText(/^More options/).click();
  const closed = !await limit.isVisible();
  await page.getByRole("button", { name: "Queue job" }).click();
  ok(closed && await limit.waitFor().then(() => true, () => false), "a closed fold opens for the field that is wrong");
  await page.close();
}
{
  const { page } = await install({});
  await page.unroute(`${BASE}/launches`);
  await page.route(`${BASE}/launches`, (route) =>
    route.fulfill({ status: 503, json: { detail: "The database is busy." } }));
  await page.goto(`${BASE}/history`, { waitUntil: "domcontentloaded" });
  await page.getByText("The database is busy.").first().waitFor();
  ok(await page.getByText("No launches yet.").count() === 0 &&
     await page.getByText("could not be loaded, so").count() === 1,
     "launches that could not be loaded are not \"no launches\"");
  await page.close();
}

{
  // Lambda also sells a machine without a GPU, often in stock and for $0.20 an
  // hour. As the cheapest it was what every form proposed.
  const status = {};
  const { page, welcome } = await install(status);
  await page.getByRole("button", { name: "Skip for now" }).click();
  await welcome.waitFor({ state: "detached" });
  status.lambda_configured = true;
  const types = await (await fetch(`${BASE}/instance-types?provider=lambda`)).json();
  types.cpu_4x_general.regions_with_capacity = ["us-east-1"];
  await page.route((url) => url.pathname === "/instance-types" &&
    url.searchParams.get("provider") === "lambda", (route) => route.fulfill({ json: types }));
  // The list of machines is the one that offers that machine.
  const proposes = async (within) => {
    const list = within.locator('select:has(option[value="cpu_4x_general"])').first();
    await list.waitFor();
    return list.inputValue();
  };
  const cheapest = (name) => types[name]?.specs.gpus > 0 &&
    types[name].regions_with_capacity.length > 0 &&
    Object.values(types).every((t) => t.specs.gpus === 0 || !t.regions_with_capacity.length ||
      t.price_usd_per_hour >= types[name].price_usd_per_hour);

  await visit(page, `${BASE}/`, "/instance-types");
  let name = await proposes(page.locator("form", { hasText: "Which GPU do I need?" }));
  ok(cheapest(name), `the launch form proposes the cheapest GPU that is free (${name})`);
  ok(await page.locator("option", { hasText: "N/A" }).count() === 0 &&
     await page.locator("option", { hasText: "CPU General" }).count() > 0,
     "a machine without a GPU has a name");
  await page.getByRole("button", { name: "Watch for a GPU" }).click();
  name = await proposes(page.locator("form", { hasText: "GPU to watch for" }));
  ok(types[name].specs.gpus > 0 && types[name].regions_with_capacity.length === 0,
     `one watches for a GPU that is not free (${name})`);
  await page.getByRole("button", { name: "+ Launch Workspace" }).click();
  name = await proposes(page.locator("form", { hasText: "Launch Workspace" }));
  ok(cheapest(name), `the workspace form proposes the cheapest GPU (${name})`);

  await visit(page, `${BASE}/jobs`, "/templates");
  await page.getByRole("button", { name: "Check that the GPU works", exact: true }).click();
  name = await proposes(page.locator("div", { hasText: "Estimated cost" }).last()
    .locator("xpath=.."));
  ok(cheapest(name), `a job's cost is estimated for a GPU (${name})`);
  await page.getByLabel(/only for this job/).check();
  name = await proposes(page.locator("label", { hasText: /^GPU/ }));
  ok(cheapest(name), `and a GPU is rented for it (${name})`);

  await visit(page, `${BASE}/storage`, "/filesystems");
  await page.getByText("Data volumes belong to Google Cloud, which is not set up here").waitFor();
  ok(await page.getByText("New filesystem").count() === 1 &&
     await page.getByText("New volume").count() === 0,
     "without Google Cloud there is no form for its volumes");

  // Shadeform could be the default cloud, and the form had no button for it.
  status.shadeform_configured = true;
  await visit(page, `${BASE}/`, "/instance-types");
  const form = page.locator("form", { hasText: "Which GPU do I need?" });
  await form.getByRole("button", { name: "Shadeform" }).click();
  await form.getByText("None (Shadeform machines have none)").waitFor({ state: "attached" });
  await form.locator("option", { hasText: "vCPUs" }).first().waitFor({ state: "attached" });
  const machines = await form.locator("select").first().locator("option").allTextContents();
  ok(machines.length > 1 && machines.every((m) => /vCPUs · [a-z]+( · |$)/.test(m)),
     `each machine of Shadeform says whose it is (${machines[0]})`);
  const cloud = (await form.locator("select").first().inputValue()).split(":")[0];
  const places = await form.locator("select").nth(1).locator("option").allTextContents();
  ok(places.length > 0 && places.every((p) => p.startsWith(`${cloud}:`) && !p.includes(`(${cloud}:`)),
     `with the places of that cloud alone, each named once (${places.join(" | ")})`);
  ok(await form.getByText("SSH key").count() === 0 &&
     await form.getByText("Create a filesystem in").count() === 0,
     "and nothing of Lambda is offered with it");
  status.shadeform_configured = false;

  status.lambda_configured = false;
  await visit(page, `${BASE}/settings`, "/preferences");
  const clouds = page.locator("label", { has: page.locator('input[name="default-provider"]') });
  // Which of them have a key comes with an answer of its own.
  await clouds.filter({ hasText: "not set up yet" }).nth(2).waitFor().catch(() => {});
  const said = await clouds.allInnerTexts();
  ok(said.length === 3 && said.every((text) => /not set up yet/.test(text)),
     `every cloud without a key is called that (${said.map((t) => t.replace(/\s+/g, " ")).join(" | ")})`);
  await page.close();
}

{
  // From a few words to a training job, as somebody tries it in the demo. Its
  // model answered with prose, so the button ended in an error; and two values
  // had to be carried from the draft into the form above it by hand.
  const call = async (path, body) => (await fetch(`${BASE}${path}`, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
  const until = async (what) => {
    for (const end = Date.now() + 60000; Date.now() < end; await new Promise((r) => setTimeout(r, 300))) {
      const found = await what();
      if (found) return found;
    }
    throw new Error(`waited in vain: ${what}`);
  };
  const connected = async () =>
    (await call("/instances")).instances.find((i) => i.connection_state === "connected");
  if (!await connected())
    await call("/instances", { instance_type: "gpu_1x_a10", region: "us-east-1",
      filesystem: (await call("/filesystems")).filesystems[0].name,
      ssh_key_name: (await call("/ssh-keys")).ssh_keys[0] });
  const box = await until(connected);
  await call("/tasks", { template: "vllm-serve", target_instance_id: box.id,
    parameters: { model_id: "org/teacher" } });
  const brain = await until(async () => (await call("/brains")).brains.find(
    (b) => b.ref.startsWith("instance:") && b.ready));

  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  await visit(page, `${BASE}/jobs`, "/templates");
  // From the job itself: whoever chooses it has no config yet, and does not look for one
  // in a card at the end of the page.
  await page.getByLabel("Template", { exact: true }).selectOption("axolotl-finetune");
  const write = page.getByRole("button", { name: "Have a model write one" });
  await write.click();
  const teach = page.getByLabel("What should this model learn to do");
  await teach.waitFor();
  const inView = () => teach.evaluate((field) => {
    const { top, bottom } = field.getBoundingClientRect();
    return top >= 0 && bottom <= window.innerHeight;
  });
  ok(await until(inView), "the training job leads to a model that writes its config, and it comes into view");
  await page.locator("select", { has: page.locator(`option[value="${brain.ref}"]`) }).last()
    .selectOption(brain.ref);
  ok(await page.getByText("Say in a few words what the model should learn.").count() === 1,
     "the draft says what it needs");
  await page.getByLabel("What should this model learn to do").fill("tag film shots");
  // The training file is on this computer. It was chosen here and is sent with
  // the job, as the config is: neither needs a machine that runs already.
  await page.locator("[data-along]", { hasText: "if it is not there yet" }).last().locator('input[type="file"]')
    .setInputFiles({ name: "kept-tags.jsonl", mimeType: "application/json",
      buffer: Buffer.from('{"messages": [{"role": "user", "content": "Shot 1"}, {"role": "assistant", "content": "wide"}]}\n') });
  ok(await page.getByLabel("Training file").inputValue() === "kept-tags.jsonl", "a training file is chosen on this computer");
  await page.getByRole("button", { name: "Draft config" }).click();
  ok(await page.locator("pre").getByText("Mock mode: this is a fixed example").waitFor()
       .then(() => true, () => false), "the demo drafts a config, and says that it is an example");
  // Another file is named after the draft was written: the chosen one does not
  // go along under a name that the config does not know.
  await page.getByLabel("Training file").fill("other.jsonl");
  ok(await page.getByText("This draft trains on kept-tags.jsonl. Draft it again to train on other.jsonl.").isVisible(),
     "a draft for another training file says so");
  await page.getByLabel("Training file").fill("kept-tags.jsonl");
  await page.getByRole("button", { name: "Fill in the training job" }).click();
  const form = [await page.getByLabel("Template", { exact: true }).inputValue(),
    ...await Promise.all(["config_path", "output_dir"].map((name) => page.locator(`[name="${name}"]`).inputValue()))];
  ok(String(form) === "axolotl-finetune,distill-kept-tags.yaml,kept-tags-lora",
     `the draft is filled into the training job (${form})`);
  ok(await write.count() === 0, "which offers to write one only while it has none");
  // Where each part of the form begins, from the top of the page.
  const parts = await Promise.all([page.locator('[name="config_path"]'),
    page.getByText("Where it runs", { exact: true }), page.getByText("Estimated cost", { exact: true }),
    page.getByRole("button", { name: "Queue job" })].map(async (part) => Math.round((await part.boundingBox()).y)));
  ok(parts.every((y, i) => i === 0 || y > parts[i - 1]) && parts[3] - parts[2] < 150,
     `what it does, where it runs, what that costs, and then the button (${parts})`);
  await page.getByRole("button", { name: "Queue job" }).click();
  const job = await until(async () => (await call("/tasks")).tasks.find((t) => t.template === "axolotl-finetune"));
  ok(job.parameters.config_path === "distill-kept-tags.yaml", "and it can be queued as it is");
  ok(job.files?.map((f) => f.path).join() === "configs/distill-kept-tags.yaml,synthesized/kept-tags.jsonl",
     `with the config and the training file (${job.files?.map((f) => f.path)})`);
  ok(await page.getByText("Training config file: distill-kept-tags.yaml").waitFor().then(() => true, () => false),
     "its card says in words what was chosen");
  // The model that wrote the draft takes all of that GPU, so the job waits for it.
  const servers = (await call("/tasks")).tasks.filter((t) => t.template === "vllm-serve" && t.status === "running");
  for (const { id } of servers) await call(`/tasks/${id}/cancel`, {});
  // On the card of this job: others may have run before.
  const left = page.locator("div.rounded-lg", { has: page.getByText("Training config file: distill-kept-tags.yaml") })
    .last().getByText(/^Its files are on /);
  await left.waitFor({ timeout: 60000 }).catch(() => {});
  const where = await left.count() ? await left.innerText() : "nothing";
  ok(/, in outputs\.$/.test(where), `and where its files are, without the folder for downloads (${where})`);
  const shown = await left.getByRole("link").getAttribute("href", { timeout: 1000 }).catch(() => "");
  ok(/^\/storage\/?\?filesystem=[^&]+&folder=outputs%2F$/.test(shown), `a click opens that folder on the Storage page (${shown})`);

  // What comes after a job: its card fills in the form of the next one. Three more that
  // have succeeded are made up, on a second filesystem in another region.
  const field = (name) => page.locator(`[name="${name}"]`);
  const next = async (id, label, ...fields) => {
    await page.locator("div.rounded-lg", { has: page.getByText(id, { exact: true }) }).last()
      .getByRole("button", { name: label, exact: true }).click();
    await field(fields[0]).waitFor();
    return String([await page.getByLabel("Template", { exact: true }).inputValue(),
      ...await Promise.all(fields.map((name) => field(name).inputValue()))]);
  };
  const joined = await next(job.id, "Join it with its model", "adapter_dir", "output_name");
  ok(joined === "lora-merge,kept-tags-lora,kept-tags-lora-merged",
     `a finished training leads to the job that joins it with its model (${joined})`);

  let held = 10;
  const made = (id, template, parameters) => ({ ...job, id, template, parameters, status: "succeeded",
    auto_manage: false, lifecycle: null, depends_on: [], deps: [], files: undefined, results: undefined,
    instance_id: box.id, output_paths: ["/lambda/nfs/second-data/models"] });
  await page.route((url) => url.pathname === "/tasks", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const { tasks } = await (await route.fetch()).json();
    return route.fulfill({ json: { tasks: [...tasks,
      made("made-rows", "llm-synthesize", { input_path: "mails.csv", instruction: "tag", output_name: "mails",
        holdout_pct: held }),
      made("made-judge", "llm-judge", { input_name: "mails.jsonl", criteria: "short" }),
      made("made-merge", "lora-merge", { adapter_dir: "mails-lora", output_name: "mails-8b" }),
      made("made-small", "gguf-quantize", { model_dir: "mails-8b", output_name: "mails-8b" })] } });
  });
  await page.route((url) => url.pathname === "/filesystems", async (route) => {
    const said = await (await route.fetch()).json();
    said.filesystems.push({ ...said.filesystems[0], id: "second", name: "second-data", region: "us-west-2" });
    return route.fulfill({ json: said });
  });
  await visit(page, `${BASE}/jobs`, "/templates");
  const small = await next("made-merge", "Make a small copy (GGUF)", "model_dir", "output_name");
  ok(small === "gguf-quantize,mails-8b,mails-8b", `a joined model to the one that makes it small (${small})`);
  await page.getByText("On a new GPU, only for this job", { exact: true }).click();
  const place = page.locator("fieldset", { hasText: "Where it runs" }).locator("select");
  ok(await until(async () => await place.count() === 4 && await place.nth(3).inputValue() !== "")
       && await place.nth(3).inputValue() === "second-data",
     `and its new machine gets the filesystem that the model is on (${await place.nth(3).inputValue()})`);
  await place.nth(2).selectOption("us-east-1");
  ok(await page.getByText("The job before wrote its files to second-data.").waitFor().then(() => true, () => false),
     "another one is possible, and it says what that means");
  const served = await next("made-merge", "Run it on a GPU", "model_id");
  ok(served === "vllm-serve,/data/models/mails-8b", `or to a server for it (${served})`);

  const button = (id, name) => page.locator("div.rounded-lg", { has: page.getByText(id, { exact: true }) }).last()
    .getByRole("button", { name, exact: true });
  await button("made-judge", "Train a model on the good part").click();
  await teach.waitFor();
  ok(await page.getByLabel("Training file").inputValue() === "kept-mails.jsonl" && await until(inView),
     "scored training data leads to the config of a training on its good part");
  await button("made-small", "Put it on this computer").click();
  const pull = page.getByPlaceholder("my-student.gguf");
  await pull.waitFor();
  ok(await pull.inputValue() === "mails-8b.gguf", "and a small copy to this computer, with its name filled in");
  // Its machine does not have that filesystem: as after a job on a GPU of its own, which ends it.
  const from = page.getByLabel("Pull a model from");
  const pulled = [];
  await page.route(`${BASE}/models/pull`, (route) => {
    pulled.push(route.request().postDataJSON());
    return route.fulfill({ status: 503, json: { detail: "No keys. They are saved under Settings, S3 storage keys." } });
  });
  await page.getByRole("button", { name: "Pull", exact: true }).click();
  await page.getByRole("link", { name: "Settings, S3 storage keys" }).waitFor();
  ok(JSON.stringify(pulled) === JSON.stringify([{ filesystem: "second-data", name: "mails-8b.gguf" }]) &&
     await pull.inputValue() === "mails-8b.gguf",
     `it comes from the filesystem, without a machine (${JSON.stringify(pulled)})`);
  await from.selectOption(box.id);
  await page.getByRole("button", { name: "Pull", exact: true }).click();
  await until(() => pulled.length === 2);
  ok(pulled[1]?.instance_id === box.id && !pulled[1].filesystem, "or over the connection of one that is chosen");
  // Without the storage's keys it was only said after the click (Phase 627).
  const itsKeys = (url) => url.pathname === "/settings/status";
  await page.route(itsKeys, async (route) => route.fulfill({ json: {
    ...await (await route.fetch()).json(), mock: false, s3_configured: false } }));
  await visit(page, `${BASE}/jobs`, "/templates");
  await button("made-small", "Put it on this computer").click();
  await page.getByText(/^Without a machine this needs Lambda's keys/).waitFor();
  const press = page.getByRole("button", { name: "Pull", exact: true });
  ok(await press.isDisabled() && await page.getByRole("link", { name: "Settings, S3 storage keys" }).count() === 1,
     "without the keys of the storage the form says so, and where they go");
  await from.selectOption(box.id);
  ok(await until(() => press.isEnabled()) && await page.getByText(/^Without a machine this needs/).count() === 0,
     "a machine that is there needs none");
  await page.unroute(itsKeys);

  // The same from the other side: a form that wants the name of something that a job
  // wrote. The file with the held-back questions had to be known by heart.
  await visit(page, `${BASE}/jobs`, "/templates");
  await page.getByRole("button", { name: "Compare a trained model with its teacher" }).click();
  const compare = page.locator("form").first();
  const offered = (name) => compare.getByRole("button", { name, exact: true });
  await offered("eval-mails.jsonl").click();
  await offered("mails-8b").click();
  const test = String(await Promise.all(["eval_name", "student_path", "output_name"].map((n) => field(n).inputValue())));
  ok(test === "eval-mails.jsonl,mails-8b,mails-8b-scores" && await compare.getByText("From your jobs:").count() === 0,
     `a form offers what earlier jobs wrote for it (${test})`);
  held = 0;
  await visit(page, `${BASE}/jobs`, "/templates");
  await page.getByRole("button", { name: "Compare a trained model with its teacher" }).click();
  await compare.getByText("No job in the history held rows back.").waitFor();
  const nothing = await offered("eval-mails.jsonl").count();
  await offered("Have the teacher answer new rows").click();
  ok(nothing === 0 && await until(() => field("holdout_pct").isVisible()) &&
     await page.getByLabel("Template", { exact: true }).inputValue() === "llm-synthesize",
     "a comparison without held-back rows says where to get new ones");
  await page.getByLabel("Template", { exact: true }).selectOption("lora-merge");
  await page.locator('[name="output_name"]').fill("my-own-name");
  await offered("kept-tags-lora").click();
  ok(await field("adapter_dir").inputValue() === "kept-tags-lora" && await field("output_name").inputValue() === "my-own-name",
     "and leaves a name alone that somebody has typed");
  await page.getByRole("button", { name: "Draft a config", exact: true }).click();
  // By its title: the card of the job that wrote it has a button of the same name.
  await page.getByTitle("mails.jsonl, on second-data", { exact: true }).click();
  const trainsOn = page.getByLabel("Training file");
  ok(await until(async () => await trainsOn.inputValue() === "mails.jsonl"),
     `so does the panel that writes a training config (${await trainsOn.inputValue()})`);
  await page.close();
}

{
  // Writing training data asks a model on the job's own machine. The form had a port for
  // it, 8080, folded away. The only model was at 8081: the job waited for nobody and failed.
  const page = await browser.newPage({ viewport: { width: 1320, height: 880 } });
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  const one = (name, port, more = {}) => ({ model_id: name, port, task_id: `task-${name}`, running: true,
    instance_id: `i-${name}`, machine: `a10-${port}`, gives_embeddings: null, ...more });
  let models = [];
  const until = async (test) => {
    for (let i = 0; i < 50 && !await test(); i++) await page.waitForTimeout(200);
    return test();
  };
  await page.route(`${BASE}/models/askable`, (route) => route.fulfill({ json: { models } }));
  const sent = [];
  await page.route((url) => url.pathname === "/tasks", (route) => {
    if (route.request().method() !== "POST") return route.continue();
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 409, json: { detail: "Seen." } });
  });
  const field = (name) => page.locator(`[name="${name}"]`);
  const open = async () => {
    await visit(page, `${BASE}/jobs`, "/templates");
    await page.getByRole("button", { name: "Have a model write training data" }).click();
    await field("input_path").fill("rows.csv");
    await field("instruction").fill("Summarize");
  };
  await open();
  await page.getByText("This job asks a model on its own machine, and none runs right now.").waitFor();
  ok(await field("teacher_base_url").isVisible() && await page.getByText("Where it runs").count() === 1,
     "a job that asks a model says that none runs, and takes the address of one elsewhere");
  await field("teacher_base_url").fill("https://models.example/v1");
  models = [one("vectors", 8080, { gives_embeddings: true }), one("teacher", 8081), one("other", 8082)];
  const which = field("asked_model");
  await which.waitFor({ timeout: 15000 });
  ok(await which.inputValue() === "elsewhere" &&
     await field("teacher_base_url").inputValue() === "https://models.example/v1",
     "a model that starts later takes nothing away that somebody has typed");
  await open();
  await which.waitFor();
  ok(await which.inputValue() === "task-teacher" && await page.getByText("Where it runs").count() === 0 &&
     await field("teacher_base_url").count() === 0 && await field("port").count() === 0,
     "one that runs is proposed, by its name, and there is no question about a port or a machine");
  await which.selectOption("task-other");
  await page.getByRole("button", { name: "Queue job" }).click();
  await until(() => sent.length === 1);
  ok(sent[0]?.parameters.port === "8082" && sent[0].target_instance_id === "i-other" && !sent[0].auto_manage,
     `the job is sent to the chosen model (${JSON.stringify(sent[0]?.parameters)} ${sent[0]?.target_instance_id})`);
  models = models.slice(0, 2);
  await page.getByText("other does not run any more.").waitFor({ timeout: 15000 });
  await page.getByRole("button", { name: "Queue job" }).click();
  await page.waitForTimeout(500);
  ok(sent.length === 1 && await which.inputValue() === "", "one that has ended is not replaced by another unasked");
  models = [];
  await open();
  await page.getByText("Run a model first").click();
  ok(await until(async () => /action=deploy/.test(page.url()) ||
       await page.getByLabel("Template", { exact: true }).inputValue() === "vllm-serve"),
     "and without one the way to a model is there");
  await page.close();
}

{
  // The models to start with were eighteen chips in a heap. What each is good for stood in
  // a tooltip, what its machine costs nowhere, and nothing led from here to that machine.
  const page = await browser.newPage({ viewport: { width: 1320, height: 880 } });
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  await page.route(`${BASE}/instances`, (route) => route.fulfill({ json: {
    instances: [], clouds_not_answering: [], turned_off: [] } }));
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.getByLabel("Template", { exact: true }).selectOption("vllm-serve");
  const sizes = page.getByRole("group", { name: "GPU they need" });
  await sizes.getByText(/^from \$/).first().waitFor();
  const size = (name) => sizes.getByRole("button", { name });
  ok(await sizes.getByRole("button").count() === 5 &&
     await size(/^24 GB/).getAttribute("aria-pressed") === "true",
     "the models to start with are sorted by the GPU they need, the smallest first");
  const model = (name) => page.getByRole("button", { name });
  ok(await model(/^MiniCPM5 15B recommended/).count() === 1 && await model(/^Amazon Ergo/).count() === 0,
     "one of each size is recommended, and only that size is shown");
  await size(/^8x 180 GB/).click();
  await model(/^Amazon Ergo/).click();
  const typed = page.locator('[name="model_id"]');
  ok(await typed.inputValue() === "Amazon-FMR/Ergo" &&
     await model(/^Amazon Ergo/).getAttribute("aria-pressed") === "true" &&
     await page.locator('[name="enable_expert_parallel"]').inputValue() === "true",
     "a click fills in the name and what this model needs");
  ok(await page.locator('[name="tool_call_parser"]').inputValue() === "ergo" &&
     !await page.locator('[name="tool_call_parser"]').isVisible() &&
     /\d set/.test(await page.getByText(/^More options/).innerText()),
     "what it filled in is counted and stays folded away");
  const limit = page.getByText("The cheapest one is over the hourly spend limit on its own");
  ok(await limit.getByRole("link", { name: "Settings -> Spending guardrails" }).getAttribute("href") ===
       "/settings?tab=limits",
     "a size above the spending limit says so, and leads to the limit");
  ok(await page.getByRole("link", { name: "Rent a machine for Amazon Ergo", exact: true }).getAttribute("href") ===
       "/models?action=deploy&model=Amazon-FMR%2FErgo", "and the way to a machine stands beside the model");
  await page.getByRole("link", { name: "deploy the model from the Models page", exact: true }).click();
  const asked = page.locator("#deploy-model");
  await asked.waitFor();
  ok(await asked.inputValue() === "Amazon-FMR/Ergo",
     "and the way to a machine for it takes the model along");
  const form = page.getByRole("dialog");
  const tab = (name) => form.getByRole("group", { name: "GPU they need" }).getByRole("button", { name });
  await form.getByRole("button", { name: /^Amazon Ergo/, pressed: true }).waitFor();
  ok(await tab(/^8x 180 GB/).getAttribute("aria-pressed") === "true" &&
     await form.getByRole("link", { name: /^Rent a machine for/ }).count() === 0,
     "the same models stand in that form, at the size of the one that was asked for");
  await tab(/^24 GB from \$/).click();
  await form.getByRole("button", { name: /^gpt-oss 20B/ }).click();
  ok(/gpt-oss-20b/.test(await asked.inputValue()), "a click takes another one, also one that is not the first of its size");
  await asked.fill("Amazon-FMR/Ergo");
  await page.getByRole("button", { name: "Find machines that fit" }).click();
  const plan = page.getByTestId("serving-plan-preview");
  await plan.getByText("No machine can be launched for it now", { exact: true }).waitFor();
  ok(await plan.locator('input[type="radio"]:checked').count() === 0 &&
     /fits, but over the hourly spend limit/.test(await plan.locator("tbody tr").first().innerText()) &&
     await plan.getByRole("button", { name: "Launch and run it" }).isDisabled(),
     "a model above the limit: the machine that fits comes first, and none that is too small is chosen");
  const rows = await plan.locator("tbody tr").allInnerTexts();
  ok(rows.length > 0 && !rows.some((row) => /too small/.test(row)) &&
     await plan.getByText(/^\d+ machines are too small for it/).count() === 1,
     `machines that are too small are counted, not listed (${rows.length} rows)`);
  await page.goBack();
  await page.getByLabel("Template", { exact: true }).selectOption("vllm-serve");
  await model(/^MiniCPM5 15B/).click();
  await typed.fill("somebody/else");
  ok(await page.getByRole("button", { name: /^MiniCPM5 15B/, pressed: false }).waitFor()
       .then(() => true, () => false),
     "whoever types another model has chosen none of them");
  // SGLang had an empty field and no model to begin with (Phase 601).
  await page.getByLabel("Template", { exact: true }).selectOption("sglang-serve");
  await model(/^gpt-oss 20B recommended/).waitFor();
  ok(await sizes.getByRole("button").count() === 4 && await model(/^MiniCPM5 15B/).count() === 0 &&
     await typed.inputValue() === "",
     "SGLang has models of its own to start with, and nothing of the other job is left in the form");
  await model(/^gpt-oss 20B/).click();
  const parser = page.locator('[name="tool_call_parser"]');
  ok(await typed.inputValue() === "openai/gpt-oss-20b" && await parser.inputValue() === "gpt-oss",
     `a click fills in what SGLang calls the form of its tool calls (${await parser.inputValue()})`);
  await page.getByRole("link", { name: "Rent a machine for gpt-oss 20B", exact: true }).click();
  await asked.waitFor();
  ok(await asked.inputValue() === "openai/gpt-oss-20b" &&
     await form.getByLabel("Program that runs it").inputValue() === "sglang",
     "and the way to a machine keeps SGLang");
  // That form showed the models of vLLM whatever program was chosen (Phase 611).
  const program = form.getByLabel("Program that runs it");
  const offered = form.getByRole("button", { name: /^Qwen4 35B-A3B/ });
  await form.getByRole("button", { name: /^gpt-oss 20B recommended/, pressed: true }).waitFor();
  ok(await tab(/GB/).count() === 4, "and shows the models of SGLang there");
  await program.selectOption("auto");
  await tab(/^8x 180 GB/).waitFor();
  await tab(/^40 GB/).click();
  ok(/Run by llama\.cpp/.test(await offered.innerText()) &&
     await form.getByRole("button", { name: /recommended/ }).count() === 1,
     "whoever leaves the program to Manifold is shown what only llama.cpp runs as well");
  await offered.click();
  ok(await asked.inputValue() === "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M", "and a click takes it");
  await program.selectOption("vllm");
  await form.getByRole("button", { name: /^MiniCPM5 15B/ }).waitFor();
  await tab(/^40 GB/).click();
  ok(await offered.count() === 0 && await asked.inputValue() === "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
     "for vLLM it is not offered, and what stands in the form stays");
  await asked.fill("somebody/else");
  // It is one of the newest: whoever looks for it is told what runs it (Phase 615).
  const other = { name: "Use llama.cpp for Qwen4 35B-A3B", exact: true };
  await form.getByRole("button", other).click();
  await form.getByRole("button", { name: /^Qwen4 35B-A3B recommended/, pressed: true }).waitFor();
  ok(await program.inputValue() === "llamacpp" &&
     await asked.inputValue() === "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
     "but it is named there, and a click takes it with the program that runs it");
  // The same for llama.cpp, whose field has another name (Phase 603).
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  const job = page.getByLabel("Template", { exact: true });
  await job.selectOption("vllm-serve");
  await model(/^MiniCPM5 15B/).waitFor();
  ok(await page.getByRole("button", other).count() === 0, "at a size where it does not run it is not named");
  await size(/^40 GB/).click();
  await page.getByRole("button", other).click();
  await model(/^Qwen4 35B-A3B recommended/).waitFor();
  ok(await job.inputValue() === "llamacpp-serve" &&
     await page.locator('[name="model"]').inputValue() === "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
     "on the Jobs page the click goes to the job of llama.cpp, with the model filled in");
  await size(/^40 GB/).click();
  await model(/^Qwen4 35B-A3B recommended/).click();
  const file = page.locator('[name="model"]');
  ok(await sizes.getByRole("button").count() === 3 &&
     await file.inputValue() === "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" &&
     await model(/^Qwen4 35B-A3B/).getAttribute("aria-pressed") === "true",
     "llama.cpp has models to start with too, each with the size of its file");
  await page.getByRole("link", { name: "Rent a machine for Qwen4 35B-A3B", exact: true }).click();
  await asked.waitFor();
  await form.getByRole("button", { name: /^Qwen4 35B-A3B recommended/, pressed: true }).waitFor();
  ok(await asked.inputValue() === "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" &&
     await program.inputValue() === "llamacpp" && await tab(/GB/).count() === 3,
     "and the way to a machine takes that file along, to the models of llama.cpp");

  // A model that a job wrote, when no machine is there any more (Phase 624): the link left
  // it out, and the button of that form stayed grey, because nobody can read its size.
  const at = new Date().toISOString();
  await page.route((url) => url.pathname === "/tasks", (route) => route.fulfill({ json: { tasks: [{
    id: "made-merge", template: "lora-merge", parameters: { adapter_dir: "mails-lora", output_name: "mails" },
    status: "succeeded", instance_id: "gone", target_instance_id: null, exit_code: 0, error: null,
    created_at: at, started_at: at, finished_at: at, depends_on: [], deps: [], created_by: "owner",
    output_paths: ["/lambda/nfs/manifold-data/models"] }] } }));
  let deployed = null;
  await page.route((url) => url.pathname === "/models/deploy", (route) => {
    deployed = route.request().postDataJSON();
    return route.fulfill({ status: 503, json: { detail: "not today" } });
  });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Run it on a GPU", exact: true }).click();
  await page.getByRole("link", { name: "deploy the model from the Models page", exact: true }).click();
  await asked.waitFor();
  ok(await asked.inputValue() === "/data/models/mails", "the way to a machine takes a model of one's own along");
  await page.getByRole("button", { name: "Find machines that fit" }).click();
  await plan.getByText(/^Manifold cannot tell how much memory this model needs/).waitFor();
  const run = plan.getByRole("button", { name: "Launch and run it" });
  ok(await plan.locator('input[type="radio"]:checked').count() === 0 && await run.isDisabled(),
     "none is picked for a model whose size nobody can read");
  const usable = plan.locator("tbody tr").filter({ hasText: "Lambda AI" })
    .filter({ hasNotText: /, but |running already/ });
  await usable.first().locator('input[type="radio"]').check();
  const disk = plan.getByLabel("Filesystem that the model is on");
  await disk.locator('option[value="manifold-data"]').waitFor({ state: "attached" });
  ok(await disk.inputValue() === "manifold-data" && await run.isEnabled(),
     "whoever chooses one can launch it, with the filesystem that the model is on");
  await disk.selectOption("");
  ok(await run.isDisabled(), "and not without it");
  await disk.selectOption("manifold-data");
  await run.click();
  await form.getByText("not today").waitFor();
  ok(deployed.model_id === "/data/models/mails" && deployed.filesystem === "manifold-data" &&
     deployed.region === "us-east-1", `that is what is sent (${JSON.stringify(deployed)})`);

  // With the storage's keys Manifold reads the model itself, and says where it is (Phase 625).
  await page.route((url) => url.pathname === "/models/plan", async (route) => {
    const sent = route.request().postDataJSON();
    const said = await (await route.fetch({
      postData: JSON.stringify({ ...sent, model_id: "Qwen/Qwen3-8B" }) })).json();
    await route.fulfill({ json: { ...said, model_id: sent.model_id,
      model: { ...said.model, source: "local", filesystem: "manifold-data" } } });
  });
  await page.goto(`${BASE}/models?action=deploy&model=%2Fdata%2Fmodels%2Fmails`,
    { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Find machines that fit" }).click();
  await plan.locator('input[type="radio"]:checked').waitFor();
  await usable.first().locator('input[type="radio"]').check();
  await disk.locator('option[value="manifold-data"]').waitFor({ state: "attached" });
  ok(await disk.inputValue() === "manifold-data",
     "a model that was found on a filesystem is launched with that one, though nobody named it");
  await page.close();
}

await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} failed:\n- ${fail.join("\n- ")}`);
  process.exit(1);
}
console.log("\nall passed");
