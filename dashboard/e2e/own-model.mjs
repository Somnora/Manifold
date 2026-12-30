// From a link on Hugging Face to a model that runs on this computer.
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend). The repository is one of its fixtures; the download, the
// library and the runner are made up here, so nothing is fetched or started:
//   BASE=http://127.0.0.1:8123 node e2e/own-model.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
//
// Before, only somebody who knew the exact name of a file could download it,
// the page then said that nothing could run it, and a start that failed gave
// no reason.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const REPO = "bartowski/Qwen_Qwen3-8B-GGUF";
const FILE = "Qwen_Qwen3-8B-Q4_K_M.gguf";
const fail = [];
const ok = (cond, msg, got) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}${cond || got === undefined ? "" : ` (got: ${got})`}`);
  if (!cond) fail.push(msg);
};
const until = async (test, ms = 8000) => {
  for (const end = Date.now() + ms; Date.now() < end; await new Promise((r) => setTimeout(r, 50)))
    if (await test()) return true;
  return false;
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.setDefaultTimeout(15000);
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));

const sent = [];
let pulls = [], models = [], runners = [], brains = [];
const answer = (path, get, other = {}) => page.route(`${BASE}${path}`, (route) => {
  const request = route.request();
  if (request.method() === "GET") return route.fulfill({ json: get() });
  sent.push([request.method(), new URL(request.url()).pathname, request.postDataJSON()]);
  return route.fulfill({ json: other });
});
await answer("/models/pulls", () => ({ pulls }));
await answer("/models/pull", () => ({}), { pull: {} });
await answer("/models/local", () => ({
  models, library_path: "/models", ollama_available: false, ollama_models: null }));
await answer(`/models/local/${FILE}`, () => ({}), { deleted: FILE, freed_bytes: 5e9 });
await answer("/local-runners", () => ({
  engines: { llamacpp: { available: true, command: ["llama-server"] } }, runners }));
await answer("/local-runners/start", () => ({}), { runner: {} });
await answer("/brains", () => ({ brains }));

const files = page.getByTestId("hub-files");
const row = files.locator("li", { hasText: FILE });
const address = page.getByLabel(/^Repository/);
const look = page.getByRole("button", { name: "Show files" });
const main = async () => (await page.locator("main").innerText()).replace(/\s+/g, " ");
const says = (text) => until(async () => (await main()).includes(text));

// 1. Find it.
await page.goto(`${BASE}/models?tab=local`, { waitUntil: "domcontentloaded" });
await address.fill("org/unknown");
await look.click();
ok(await says("org/unknown: "), "a repository that cannot be read says so");
ok(!(await main()).includes("has no GGUF model"), "and is not called empty");
await address.fill(`https://huggingface.co/${REPO}/blob/main/${FILE}`);
await look.click();
await files.waitFor();
ok((await files.locator("li").count()) > 2, "a link lists the files of its repository");
ok(/ GB/.test(await row.innerText()), "with their sizes", await row.innerText());

await page.route(`${BASE}/models/hub-files?repo=org%2Fpictures`, (route) => route.fulfill({ json: {
  repo: "org/pictures", asked: null, reachable: true, error: null, memory_gb: 16,
  cannot_run: "org/pictures cannot be served here: it makes images",
  files: [{ quant: "Q4_0", file: "p-Q4_0.gguf", parts: 1, size_gb: 2, in_library: false }] } }));
ok(!(await main()).includes("cannot be served here"), "nothing is said against a model that runs");
await address.fill("org/pictures");
await look.click();
ok(await says("org/pictures cannot be served here: it makes images."),
  "a model that llama.cpp cannot load is named before the download");
await address.fill(`https://huggingface.co/${REPO}/blob/main/${FILE}`);
await look.click();
await row.waitFor();

// 2. Download it.
await row.getByRole("button", { name: "Download" }).click();
ok(await until(() => sent.length === 1) && sent[0][2].hf_repo === REPO
   && sent[0][2].hf_filename === FILE, "one click asks for that file", JSON.stringify(sent));
const pull = { pull_id: "p1", name: FILE, source: "huggingface", status: "running",
  bytes_done: 1e9, total_bytes: 5e9, speed_mbps: 12, error: null };
pulls = [pull];
ok(await until(async () => (await row.innerText()).includes("downloading")), "it is under way");
pulls = [{ ...pull, status: "succeeded", bytes_done: 5e9 }];
models = [{ name: FILE, path: `/models/${FILE}`, size_bytes: 5e9,
  suggested_ollama_name: "qwen", installed: null }];
ok(await until(async () => (await row.innerText()).includes("on this computer")),
   "then it is on this computer");

// 3. Run it.
const mine = page.getByTestId("local-models").locator("li", { hasText: FILE });
await mine.getByRole("button", { name: "Run" }).click();
const form = page.getByRole("dialog");
ok((await form.getByLabel(/^Model/).inputValue()) === FILE, "Run needs no typing");
const runner = { id: "lr_1", engine: "llamacpp", model: FILE, served_model: FILE,
  endpoint_name: "x", host: "127.0.0.1", port: 18100, base_url: "http://127.0.0.1:18100/v1",
  brain_ref: "local:x/m", context_length: 32768, status: "running", pid: 1,
  exit_code: null, reason: null, started_at: "", stopped_at: null, log_tail: [] };
const brain = { ref: "local:x/m", kind: "local", label: FILE, model: FILE, detail: "", ready: false };
runners = [runner];
brains = [brain];
await form.getByRole("button", { name: "Start model" }).click();
await form.waitFor({ state: "detached" });
ok(sent.at(-1)[1] === "/local-runners/start" && sent.at(-1)[2].model === FILE,
   "the server is started with it");
ok(await says("/v1 · loading"), "a server that does not answer yet is loading, not running");
brains = [{ ...brain, ready: true }];
ok(await says("/v1 · ready"), "and ready when it does");

// 4. It fails.
runners = [{ ...runner, status: "failed", exit_code: 1, reason: "the file is damaged",
  log_tail: ["loading", "the file is damaged"] }];
brains = [];
ok(await says("the file is damaged"), "a start that failed says why");
await page.getByRole("button", { name: "Start again" }).click();
ok((await form.getByLabel(/^Model/).inputValue()) === FILE, "and can be tried again");
await page.keyboard.press("Escape");

// 5. Delete it.
await page.getByRole("button", { name: "On this computer", exact: true }).click();
await mine.getByRole("button", { name: "Delete" }).click();
ok((await form.innerText()).includes(FILE) && sent.at(-1)[0] !== "DELETE",
   "deleting asks first");
await form.getByRole("button", { name: "Delete" }).click();
ok(await until(() => sent.at(-1)[0] === "DELETE"), "and then does it");
models = [];
// Another part of the page was open meanwhile, and the list has to be asked for again.
await address.fill(`https://huggingface.co/${REPO}/blob/main/${FILE}`);
await look.click();
await row.waitFor();
ok(await until(async () => await row.getByRole("button", { name: "Download" }).count() === 1),
   "and it can be downloaded again", await row.innerText());

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall passed");
process.exit(fail.length ? 1 : 0);
