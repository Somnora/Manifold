// Does "try again" on a refused termination ever delete the files?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/refused-termination.mjs
//
// The box, its unsaved files and the refusal are the backend's own. Only the
// case that mock mode cannot make is put in between: the link to the box is
// down, so nobody can look. The page took that for "nothing left to save", said
// "Saved 0 file(s) to null" and terminated.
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

// A box, and a policy under which its files can be saved nowhere.
const policy = (await call("GET", "/preferences")).preferences.data_safety;
await call("PUT", "/preferences", { data_safety: { to_filesystem: false, to_local: false } });
const { launch } = await call("POST", "/instances", {
  instance_type: "gpu_1x_a10",
  region: "us-east-1",
  filesystem: "manifold-data",
});
let box;
for (let i = 0; i < 120 && !box; i++) {
  const id = (await call("GET", `/launches/${launch.id}`)).lambda_instance_id;
  const { instances } = await call("GET", "/instances");
  box = instances.find((x) => x.id === id && x.connection_state === "connected");
  if (!box) await sleep(500);
}
if (!box) throw new Error("the mock box never came up");

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
const asked = []; // every termination the page asks for
page.on("request", (r) => {
  if (r.method() === "DELETE") asked.push(r.url());
});
const cannotLook = {
  instance_id: box.id, attempted: false, files_found: null,
  check_error: "no SSH connection to 192.0.2.10", synced_to: null, sync_error: "",
  downloaded: [], downloaded_bytes: 0, skipped: [], unsaved: [], local_dir: null,
};
const shot = async (name) => {
  if (process.env.SHOTS)
    await page.screenshot({ path: `${process.env.SHOTS}/${name}.png`, fullPage: true });
};

// 1. The refusal, all of it real.
await page.goto(BASE, { waitUntil: "domcontentloaded" });
await page.getByRole("button", { name: "Terminate", exact: true }).first().click();
await page.getByRole("button", { name: "Save files & terminate" }).click();
const notice = page.getByText(/Kept running: \d+ files? could not be saved/);
await notice.waitFor({ timeout: 30000 });
const files = await page.getByText("checkpoints/step-2000.safetensors").count();
ok(files === 1 && asked.length === 1, "a refused termination names the files");

// 2. Try again while nobody can look: nothing may be terminated.
await page.route(`${BASE}/instances/${box.id}/rescue`, (route) =>
  route.fulfill({ json: { rescue: cannotLook } }));
await page.getByRole("button", { name: "Try saving them again, then terminate" }).click();
await page.getByText(`Could not look for unsaved files: ${cannotLook.check_error}`)
  .waitFor({ timeout: 30000 })
  .then(() => ok(true, "the page says that nobody could look"),
        () => ok(false, "the page says that nobody could look"));
await sleep(1000);
ok(asked.length === 1, `and asks for no termination (${asked.length - 1} more)`);
ok(!(await page.locator("body").innerText()).includes("Saved 0 file"),
   "nor claims to have saved anything");
ok(await notice.isVisible(), "the notice with the files stays");
await shot("cannot-look");

// 3. The backend still knows the files, and says why it could not look.
const known = (await (await fetch(`${BASE}/instances/${box.id}`, { method: "DELETE" })).json());
const closed = { path: "train/run1/", size_bytes: null, modified: null, unread: true };
await page.reload({ waitUntil: "domcontentloaded" });
await page.route(`${BASE}/instances/${box.id}*`, (route) =>
  route.request().method() !== "DELETE" ? route.continue() : route.fulfill({
    status: 409,
    json: { ...known, unpersisted_files: [...known.unpersisted_files, closed],
            rescue: { ...cannotLook, unsaved: known.unpersisted_files } },
  }));
await page.getByRole("button", { name: "Terminate", exact: true }).first().click();
await page.getByRole("button", { name: "Save files & terminate" }).click();
await page.getByText(/Kept running: \d+ files? and 1 place that cannot be read could not be saved/)
  .waitFor({ timeout: 30000 });
const text = await page.locator("body").innerText();
ok(/train\/run1\/\s*cannot be read/.test(text) && !text.includes("NaN"),
   "a folder that nobody could open is listed, with no size");
ok(text.includes("Could not look at the machine just now") && text.includes(cannotLook.check_error),
   "a refusal on what an earlier look found says so");
ok(!text.includes("Nowhere to put them"), "and does not blame the settings");
await shot("known-from-before");

// 4. Copied to this computer, for this machine alone. It has no filesystem
// here, and "try again" could never work.
const tooBig = "larger than the limit of 25 GB";
await page.unrouteAll();
await page.route((url) => url.pathname === "/instances", async (route) => {
  const response = await route.fetch();
  const json = await response.json();
  for (const x of json.instances) x.filesystems = [];
  return route.fulfill({ response, json });
});
let rescue = { ...cannotLook, files_found: 1, check_error: "" };
await page.route(`${BASE}/instances/${box.id}*`, (route) =>
  route.request().method() !== "DELETE" ? route.continue() : route.fulfill({
    status: 409, json: { ...known, rescue } }));
await page.reload({ waitUntil: "domcontentloaded" });
await page.getByRole("button", { name: "Terminate", exact: true }).first().click();
await page.getByRole("button", { name: "Save files & terminate" }).click();
const copy = page.getByRole("button", { name: "Copy them to this computer, then terminate" });
const again = page.getByRole("button", { name: "Try saving them again, then terminate" });
await copy.waitFor({ timeout: 30000 });
ok(await again.count() === 0
   && await page.getByText("It has no filesystem that they could be copied to.").count() === 1,
   "without a filesystem the files can go to this computer");
ok(asked.at(-1).includes("save_here=false"), "which nobody does unasked");
rescue = { ...rescue, local_dir: "/here", skipped: [{ path: "a", size_bytes: 1, reason: tooBig }] };
await copy.click();
await page.getByText(`Not copied to this computer: ${tooBig}`).waitFor({ timeout: 30000 });
ok(asked.at(-1).includes("save_here=true") && asked.at(-1).includes("force=false")
   && await copy.count() === 0 && await again.count() === 1,
   "and one that does not fit is still there, with the reason");

// 5. "Terminate anyway" is still the way out, and leaves the backend clean.
await page.unrouteAll();
await page.getByRole("button", { name: /^Terminate anyway/ }).click();
let gone = false;
for (let i = 0; i < 40 && !gone; i++) {
  gone = !(await call("GET", "/instances")).instances.some((x) => x.id === box.id);
  if (!gone) await sleep(250);
}
ok(gone, "terminate anyway ends it");
const said = page.getByTestId("just-ended");
await said.waitFor({ timeout: 10000 }).catch(() => {});
ok(/has ended( and cost \$\d+\.\d\d)?\. Nothing was saved from its disk\./.test((await said.allInnerTexts()).join()),
   "and the page says what became of its files");
await call("PUT", "/preferences", { data_safety: policy });

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall passed");
process.exit(fail.length ? 1 : 0);
