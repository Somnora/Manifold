// Can everything on the pages be read, in words that somebody new knows, has every
// field a name, and is the spend chart as wide as its card?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/readable.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
import { chromium } from "playwright";
import { unreadable } from "./support/contrast.mjs";
import { visit } from "./support/visit.mjs";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const ask = async (path, body) => {
  const answer = await fetch(`${BASE}${path}`, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return answer.json();
};

// A machine and a finished job, so that their cards are there. The checks before
// this one may have left some.
if (!(await ask("/instances")).instances.some((i) => i.status === "active")) {
  await ask("/instances", {
    instance_type: "gpu_1x_a10", region: "us-east-1",
    filesystem: (await ask("/filesystems")).filesystems[0].name,
    ssh_key_name: (await ask("/ssh-keys")).ssh_keys[0] });
  for (const end = Date.now() + 30000; Date.now() < end; await new Promise((r) => setTimeout(r, 200)))
    if ((await ask("/instances")).instances.some((i) => i.connection_state === "connected")) break;
}
await ask("/tasks", { template: "gpu-smoke", parameters: {} });

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.setDefaultTimeout(10000);
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
const press = (name) => page.getByRole("button", { name, exact: true }).first().click();
const readable = async (what) => {
  await page.waitForTimeout(700);
  const low = await unreadable(page.locator("body"));
  ok(low.length === 0, `${what}${low.length ? `:\n        ${low.join("\n        ")}` : ""}`);
  await plain(what);
};
const plain = async (what) => {
  // Our own names for things. The audit log keeps them: it shows what was recorded.
  // Also in the choices of a list and in the hints that a mouse brings up. A
  // model's address (instance:<id>) is one of those.
  const said = await page.evaluate(() => [
    document.body.innerText,
    ...[...document.querySelectorAll("option")].map((e) => e.textContent),
    ...["title", "placeholder", "aria-label"].flatMap((name) =>
      [...document.querySelectorAll(`[${name}]`)].map((e) => e.getAttribute(name))),
  ].join("\n"));
  const ours = what.endsWith("audit") ? [] : said
    .match(/[^\n]*\b(brains?|shootouts?|capsules?|cockpit|filebases?|swarm|principals?|harness|model hub|instances?(?!:)|loopback|fixture|buckets|serving plans?|waiting_approval)\b(?!\.md)[^\n]*/gi) ?? [];
  if (ours.length) ok(false, `${what} has words of ours:\n        ${ours.join("\n        ")}`);
  // A placeholder is gone with the first letter, and a screen reader may never say it.
  const nameless = await page.evaluate(() =>
    [...document.querySelectorAll("input, select, textarea")]
      .filter((e) => e.checkVisibility() && !e.labels?.length && !e.getAttribute("aria-label"))
      .map((e) => e.outerHTML.slice(0, 160)));
  if (nameless.length) ok(false, `${what} has fields without a name:\n        ${nameless.join("\n        ")}`);
};

for (const [name, path, asksFor, ...opened] of [
  ["Machines", "/", "/instances",
    ["the hardware guide", () => page.getByText("Which GPU do I need?").click()],
    ["a chat in the dock", () => press("Chat")],
    ["files in the dock", () => press("Files")],
    ["the disk in the dock", () => press("Browse")],
    ["a new workspace", () => press("+ Launch Workspace")]],
  ["Models", "/models", "/local-runners",
    ["a model for a GPU", async () => {
      await press("+ Deploy Any Model");
      await press("Find machines that fit");
      await page.getByRole("button", { name: "Launch and run it" }).waitFor();
    }],
    ["a model for this computer", async () => {
      await page.keyboard.press("Escape");
      await press("+ Run on this computer");
    }],
    ["how an agent connects", async () => {
      await page.keyboard.press("Escape");
      await press("Connect Any Agent");
    }]],
  ["Models: this computer", "/models?tab=local", "/local-runners"],
  ["Models: comparisons", "/models?tab=evals", "/harness/evals",
    ["the run records", () => page.getByRole("button", { name: /^Run records \(/ }).click()],
    ["a new comparison", () => press("+ Compare models")]],
  ["Jobs", "/jobs", "/templates",
    ["a job that is chosen", () => press("Run a model on a GPU (vLLM)")],
    ["its rare options", () => page.getByText(/^More options/).click()],
    ["a template that is written", () => press("New template")],
    ["a config that is drafted", () => press("Draft a config")]],
  ["Storage", "/storage", "/filesystems"],
  ["Workbench", "/workbench", "/harness/sessions",
    ["a new session", () => page.getByTestId("new-workbench-session-btn").click()]],
  ["Autopilot", "/autopilot", "/autopilot/runs"],
  ["Activity: spend", "/history", "/launches"],
  ["Activity: audit", "/history?tab=audit", "/audit"],
  ["Settings", "/settings?tab=all", "/settings/status",
    ["the notifications", () => page.locator("summary", { hasText: "Machines" }).click()]],
]) {
  await visit(page, `${BASE}${path}`, asksFor);
  await readable(name);
  // The first page shows the machines at once and has no title.
  if (path !== "/") {
    const titles = await page.getByRole("heading", { level: 1 }).allInnerTexts();
    ok(titles.length === 1 && titles[0].includes(name.split(":")[0]),
       `${name}: the page says its name (${titles.join(", ")})`);
  }
  for (const [what, act] of opened) {
    await act();
    await readable(`${name}, ${what}`);
  }
  if (name === "Jobs") {
    const template = page.getByLabel("Template", { exact: true });
    const all = await template.locator("option").evaluateAll((them) => them.map((o) => o.value).filter(Boolean));
    for (const one of all) {
      await template.selectOption(one);
      await plain(`Jobs, ${one}`);
    }
    ok(all.length > 10, `the words of each job were read (${all.length})`);
  }
}

await visit(page, `${BASE}/history`, "/spend/breakdown");
const chart = page.getByRole("img", { name: "Spend over the chosen time" });
await chart.waitFor();
for (const width of [1400, 900]) {
  await page.setViewportSize({ width, height: 1000 });
  await page.waitForTimeout(300);
  const [drawn, card] = await chart.evaluate((svg) => {
    const bars = [...svg.querySelectorAll("rect")].map((r) => r.getBoundingClientRect().right);
    const box = svg.parentElement.getBoundingClientRect();
    return [Math.max(...bars) - box.left, box.width];
  });
  ok(drawn > card * 0.97 && drawn <= card + 1,
     `in a window of ${width} the chart fills its card (${Math.round(drawn)} of ${Math.round(card)})`);
}
await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} failed`);
  process.exit(1);
}
console.log("\nall passed");
