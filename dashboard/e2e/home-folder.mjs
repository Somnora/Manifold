// Files in the home folder are never saved. Does the page say so first, and
// does it delete them only after a yes?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/home-folder.mjs
//
// A mock box has an empty home folder. So the question is put in between, in
// the form tests/test_home_folder.py checks on the real backend, and the yes
// goes to the backend.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const call = async (method, path, body) => {
  const answer = await fetch(`${BASE}${path}`, {
    method,
    headers: { "content-type": "application/json" },
    body: body && JSON.stringify(body),
  });
  if (!answer.ok) throw new Error(`${method} ${path}: ${answer.status} ${await answer.text()}`);
  return answer.json();
};
const until = async (what, ready) => {
  for (let i = 0; i < 120; i++) {
    const found = await ready();
    if (found) return found;
    await sleep(500);
  }
  throw new Error(`${what} never happened`);
};
const A10 = { region: "us-east-1", filesystem: "manifold-data" };
const running = async (id) =>
  (await call("GET", "/instances")).instances.some((x) => x.id === id);

// What the backend answers while results lie in a home folder.
const question = (key, id, prefix) => {
  const files = [
    { path: `${prefix}~/results/model.pth`, size_bytes: 4100000000, modified: "" },
    { path: `${prefix}~/results/scores.json`, size_bytes: 2000, modified: "" },
  ];
  return {
    detail: "nothing was terminated", blocked: true, [key]: id,
    unpersisted_files: files, rescue: {},
    home_files: {
      count: 25, size_bytes: 4100500000, files, check_error: "",
      others: { count: 2, size_bytes: 900, newest: [`${prefix}~/train.py`, `${prefix}~/notes.md`] },
    },
  };
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
const shot = async (name) => {
  if (process.env.SHOTS)
    await page.screenshot({ path: `${process.env.SHOTS}/${name}.png`, fullPage: true });
};
const asked = []; // every termination the page asks for
const ask = (key, id, prefix, method) => (route) => {
  if (route.request().method() !== method) return route.continue();
  const url = new URL(route.request().url());
  asked.push(url.searchParams);
  return url.searchParams.get("lose_home_files") === "true"
    ? route.continue()
    : route.fulfill({ status: 409, json: question(key, id, prefix) });
};

// 1. One instance.
const { launch } = await call("POST", "/instances", { instance_type: "gpu_1x_a10", ...A10 });
const box = await until("the mock box", async () => {
  const id = (await call("GET", `/launches/${launch.id}`)).lambda_instance_id;
  return (await call("GET", "/instances")).instances.find(
    (x) => x.id === id && x.connection_state === "connected");
});
await page.route(`${BASE}/instances/${box.id}?*`, ask("instance_id", box.id, "", "DELETE"));
await page.goto(BASE, { waitUntil: "domcontentloaded" });
const terminate = async () => {
  await page.getByRole("button", { name: "Terminate", exact: true }).first().click();
  await page.getByRole("button", { name: "Save files & terminate" }).click();
};
const said = page.getByText("Still running: 25 files in its home folder would be deleted");
const yes = page.getByRole("button", { name: "Delete them and terminate" });
await terminate();
await said.waitFor({ timeout: 30000 });
let text = await page.locator("body").innerText();
ok(text.includes("~/results/model.pth") && text.includes("and 23 smaller ones"),
   "it names the biggest files and counts the rest");
ok(text.includes("and 2 other files such as scripts and logs, the newest: ~/train.py, ~/notes.md"),
   "and the scripts, which nobody is asked about alone");
ok(!text.includes("could not be saved"), "and does not say that saving failed");
await shot("instance");
await page.getByRole("button", { name: "Keep running" }).click();
ok(!(await said.isVisible()) && (await running(box.id)), "keep running keeps it running");
await terminate();
await yes.click({ timeout: 30000 });
await until("the end of the box", async () => !(await running(box.id)));
ok(asked.length === 3 && asked.every((p) => p.get("force") === "false"),
   "a yes ends it, and its scratch disk is still saved first");
const where = page.getByTestId("just-ended");
await where.waitFor({ timeout: 10000 }).catch(() => {});
ok(await until("what it cost", async () => /has ended and cost \$\d+\.\d\d\. The files of its scratch disk are in \/lambda\/nfs\/manifold-data\/ephemeral-backup\/\S+\./
  .test((await where.allInnerTexts()).join())).then(() => true, () => false), "and the page says what it cost and where they are");
const there = await where.getByRole("link").getAttribute("href");
await page.getByRole("button", { name: "Dismiss" }).click();
ok((await where.count()) === 0, "until somebody has read it");

// The link there shows them, without a machine (Phase 649), and so does the bell, for
// somebody who was not looking (Phase 652).
await page.getByRole("button", { name: /^Notifications/ }).click();
const inBell = page.getByRole("link", { name: "Show the files" }).first();
await inBell.waitFor({ timeout: 10000 }).catch(() => {});
ok((await inBell.getAttribute("href")) === there, "the bell leads to the same files");
await inBell.click();
const saved = page.getByRole("navigation", { name: "Folder" });
await until("their folder", async () => /ephemeral-backup\s*\/\s*\d{4}-\d\d-\d\d-/.test(await saved.innerText().catch(() => "")));
await until("what is in it", async () => (await page.getByRole("button", { name: "Delete", exact: true }).count()) > 0);
ok(!new URL(page.url()).search, "its link leads to them, without a machine");
await saved.getByRole("button", { name: "ephemeral-backup" }).click();
ok(await page.locator("tr", { hasText: /\d{4}-\d\d-\d\d-.+\/ *from / }).first().waitFor().then(() => true, () => false),
   "where each folder says whose files it has");
await shot("saved");
await page.goto(BASE, { waitUntil: "domcontentloaded" });

// 2. A GPU workspace.
asked.length = 0;
const cluster = await call("POST", "/clusters/launch",
                           { instance_type: "gpu_1x_a10", node_count: 1, ...A10 });
const state = async () => (await call("GET", `/clusters/${cluster.id}`)).status;
await until("the mock workspace", async () => (await state()) === "active");
await page.route(`${BASE}/clusters/${cluster.id}/terminate?*`,
                 ask("cluster_id", cluster.id, "n0:", "POST"));
await page.reload({ waitUntil: "domcontentloaded" });
const card = page.locator("div.rounded-xl, div.rounded-lg")
  .filter({ hasText: cluster.name }).filter({ has: page.getByRole("button", { name: "Terminate", exact: true }) }).last();
await card.getByRole("button", { name: "Terminate", exact: true }).click();
await page.getByRole("dialog").getByRole("button", { name: "Terminate" }).click();
await page.getByText("Still running: files in the home folder would be deleted")
  .waitFor({ timeout: 30000 });
text = await page.locator("body").innerText();
ok(text.includes("n0:~/results/model.pth") && text.includes("and 23 smaller ones"),
   "a workspace names its nodes' files as well");
ok(text.includes("and 2 others such as scripts and logs, for example n0:~/train.py"),
   "and its scripts");
await shot("workspace");
ok((await state()) === "active", "and is still whole");
await yes.click();
await until("the end of the workspace", async () => (await state()) === "terminated");
ok(asked.length === 2 && asked.every((p) => p.get("force") === "false"),
   "a yes ends it the same way");

// 3. What the copies of both take is said where storage is looked at.
await page.goto(`${BASE}/storage`, { waitUntil: "domcontentloaded" });
const copies = page.getByText("Copies from ended machines took");
await copies.waitFor({ timeout: 30000 });
ok(/took 3\.0 GB here on \w+ \d+.*until you delete them/s.test(await copies.innerText()),
   "the storage page says what the saved copies take");
await shot("storage");

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall passed");
process.exit(fail.length ? 1 : 0);
