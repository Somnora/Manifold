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
// written "4,00" was saved as 0.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const DEMO = '"/Applications/Manifold.app/Contents/Resources/backend/manifold-backend" --demo';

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

// How far apart the text and what is behind it are, as WCAG counts it.
const contrast = (locator) => locator.evaluate((element) => {
  const light = (color) => {
    const canvas = document.createElement("canvas").getContext("2d");
    canvas.fillStyle = color;
    canvas.fillRect(0, 0, 1, 1);
    const [r, g, b] = [...canvas.getImageData(0, 0, 1, 1).data].map((v) =>
      v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const style = getComputedStyle(element);
  const [a, b] = [light(style.color), light(style.backgroundColor)].sort((x, y) => y - x);
  return (a + 0.05) / (b + 0.05);
});

{
  const { page, sent, welcome } = await install({ demo: false, demo_command: DEMO });
  await welcome.waitFor();
  const command = page.getByText(DEMO, { exact: true });
  ok(await command.count() === 1, "the packaged app names its own command for the demo");
  const apart = await contrast(command);
  ok(apart > 4.5, `and one can read it (contrast ${apart.toFixed(1)})`);
  ok(await page.getByText("uv run").count() === 0, "and none that needs a checkout");

  await page.getByRole("button", { name: "Skip for now" }).click();
  await welcome.waitFor({ state: "detached" });
  ok(Boolean(sent[0]?.onboarding?.dismissed_at), "skipping is saved");
  const read = page.waitForResponse((r) => r.url() === `${BASE}/settings/status`);
  await page.reload({ waitUntil: "domcontentloaded" });
  await read;
  await page.getByText("No cloud provider key yet:").waitFor();
  await page.waitForTimeout(500);
  ok(await welcome.count() === 0, "and the welcome does not come back");
  await page.close();
}
{
  const { page, sent } = await install({ demo: false, demo_command: null });
  ok(await page.getByText("uv run uvicorn").waitFor().then(() => true, () => false),
     "a checkout is told how to start mock mode");
  await page.getByRole("button", { name: "Connect a Lambda account" }).click();
  await page.getByRole("button", { name: "I will add it later" }).click();
  await page.getByLabel("Maximum hourly burn").fill("4,00");
  await page.getByRole("button", { name: "Save limits" }).click();
  ok(await page.getByText("written like 4.00").count() === 1 && sent.length === 0,
     `an hourly limit that is no number is not saved (${JSON.stringify(sent)})`);
  await page.getByLabel("Maximum hourly burn").fill("6.50");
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
  const { page, welcome } = await install({ mock: true, demo: true, demo_command: DEMO });
  await page.getByText("This is the demo:").waitFor();
  ok(await welcome.count() === 0, "the demo says that it is one, and has no welcome");
  await page.goto(`${BASE}/settings`, { waitUntil: "domcontentloaded" });
  ok(await page.getByText("what you save here is deleted with it").waitFor()
       .then(() => true, () => false), "and that a key saved in it is lost");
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

await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} failed:\n- ${fail.join("\n- ")}`);
  process.exit(1);
}
console.log("\nall passed");
