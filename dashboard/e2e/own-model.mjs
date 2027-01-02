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
import http from "node:http";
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
await answer("/models/pulls/p0/cancel", () => ({}), { pull: {} });
await answer("/models/local", () => ({
  models, library_path: "/models", ollama_available: false, ollama_models: null }));
await answer(`/models/local/${FILE}`, () => ({}), { deleted: FILE, freed_bytes: 5e9 });
await answer("/local-runners", () => ({
  engines: { llamacpp: { available: true, command: ["llama-server"] } }, runners }));
await answer("/local-runners/start", () => ({}), { runner: {} });
await answer("/local-runners/lr_1", () => ({}), { removed: "lr_1" });
await answer("/brains", () => ({ brains }));
// What is offered goes by the memory of this computer: 16 GB here.
await page.route(`${BASE}/local-presets`, async (route) =>
  route.fulfill({ json: { ...(await (await route.fetch()).json()), memory_gb: 17.2 } }));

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
// Manifold was closed after 3 of 5 GB: it says so, and one click goes on.
pulls = [{ ...pull, pull_id: "p0", status: "unfinished", bytes_done: 3e9, kept_bytes: 3e9,
  speed_mbps: null, hf_repo: REPO, hf_filename: FILE, instance_id: null }];
ok(await says("Manifold was closed before it was done. What has arrived is kept."),
   "a download that was cut short is shown");
await page.getByRole("button", { name: "Go on", exact: true }).click();
ok(await until(() => sent.length === 2) && sent[1][2].hf_repo === REPO
   && sent[1][2].hf_filename === FILE && sent[1][2].name === FILE, "it goes on with one click",
   JSON.stringify(sent[1]));
pulls = [{ ...pulls[0], source: null, hf_repo: null, hf_filename: null }];
ok(await says("Where it came from is not known"), "one of an older Manifold is shown as well");
ok(await page.getByRole("button", { name: "Go on", exact: true }).count() === 0,
   "and does not offer what it cannot do");
await page.locator("section", { hasText: "Download from Hugging Face" })
  .getByRole("button", { name: "Delete", exact: true }).click();
ok(sent.length === 2, "deleting it is asked about first");
await page.getByRole("dialog").getByRole("button", { name: "Delete", exact: true }).click();
ok(await until(() => sent.length === 3) && sent[2][1] === "/models/pulls/p0/cancel"
   && sent[2][2].discard_partial === true, "then what had arrived is deleted",
   JSON.stringify(sent[2]));
sent.length = 1;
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
// Two models of 2024 were offered to everybody, on whatever computer (Phase 587).
const offered = form.getByRole("listitem");
await form.getByText("Downloaded at the first start: what fits the 16 GB of memory of this computer").waitFor();
const names = (await offered.allInnerTexts()).join(" | ");
ok(names.includes("MiniCPM5 15B 9.1 GB") && !names.includes("35B-A3B"),
   "what is offered fits this computer", names);
await offered.getByRole("button", { name: /^MiniCPM5 15B/ }).click();
ok((await form.getByLabel(/^Model/).inputValue()) === "openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M",
   "a click fills in its name and its file");
await form.getByLabel("Program that runs it").selectOption("mlx");
ok(await until(async () => (await offered.allInnerTexts()).join().includes("Qwen3.5 9B")),
   "MLX has models of its own");
await form.getByLabel("Program that runs it").selectOption("llamacpp");
await form.getByLabel(/^Model/).fill(FILE);
const runner = { id: "lr_1", engine: "llamacpp", model: FILE, served_model: FILE,
  endpoint_name: "x", host: "127.0.0.1", port: 18100, base_url: "http://127.0.0.1:18100/v1",
  brain_ref: "local:llamacpp-lr_1/m", context_length: 32768, no_thinking: true, download: null, status: "running", pid: 1,
  exit_code: null, reason: null, started_at: "", stopped_at: null, log_tail: [] };
const brain = { ref: "local:llamacpp-lr_1/m", kind: "local", label: FILE, model: FILE, detail: "", ready: false };
runners = [runner];
brains = [brain];
const atOnce = form.getByLabel(/^Answer at once/);
ok(!(await atOnce.isChecked()), "a model thinks first as long as nobody says otherwise");
await atOnce.check();
await form.getByRole("button", { name: "Start model" }).click();
await form.waitFor({ state: "detached" });
ok(sent.at(-1)[1] === "/local-runners/start" && sent.at(-1)[2].model === FILE,
   "the server is started with it");
ok(sent.at(-1)[2].no_thinking === true && await says("answers without thinking first"),
   "and told to answer at once, which the page says");
ok(await says("/v1 · loading") && await says("It is being loaded into memory."),
   "a server that does not answer yet is loading, not running");
// One that its program brings from Hugging Face. Nobody said how far it was (Phase 674).
const arrived = (download) => { runners = [{ ...runner, model: "org/m-GGUF", download }]; };
arrived(null);
ok(await says("nobody can say how far it is"), "a download of unknown size is no percentage");
arrived({ bytes_done: 1.5 * 2 ** 30, total_bytes: 6 * 2 ** 30 });
ok(await says("/v1 · downloading") && await says("It is being downloaded: 1.5 GB of 6.0 GB."),
   "a model that is on its way says how far it is", await main());
const bar = page.getByRole("progressbar", { name: "Downloaded" });
ok(await bar.getAttribute("aria-valuenow") === String(1.5 * 2 ** 30) &&
   await bar.evaluate((el) => Math.round((el.firstElementChild.clientWidth / el.clientWidth) * 100)) === 25, "with a bar");
await page.locator("td").getByRole("button", { name: "Chat", exact: true }).click();
ok(await until(async () => (await page.getByText("It is being downloaded: 1.5 GB of 6.0 GB.")
     .filter({ visible: true }).count()) === 2),
   "its chat can be opened already, and says the same");
if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/downloading.png` });
await page.getByTitle("Close this panel").click();
ok(!(await main()).includes("begins again"), "llama-server goes on with a download");
runners = [{ ...runners[0], engine: "mlx" }];
ok(await says("if it is stopped before that, MLX begins again from the start"), "MLX does not, and the page says so");
arrived({ bytes_done: 6 * 2 ** 30, total_bytes: 6 * 2 ** 30 });
ok(await says("It is on this computer, and is being loaded into memory."),
   "then it is only loaded", await main());
runners = [runner];
brains = [{ ...brain, ready: true }];
ok(await says("/v1 · ready"), "and ready when it does");

// One could start a model here and not talk to it (Phase 673).
const talk = page.getByRole("button", { name: "Chat", exact: true });
ok(await until(async () => (await talk.count()) === 2), "then one can talk to it");
await talk.last().click();
const field = page.getByRole("textbox", { name: "Message" });
await field.waitFor();
const dock = page.locator("div", { has: field }).last().locator("xpath=..");
const chat = async (text) => until(async () =>
  (await dock.innerText()).replace(/\s+/g, " ").includes(text));
ok(await chat(`Chatting with ${FILE} on this computer`), "the chat says with what and where",
   await dock.innerText());
ok(await page.getByRole("checkbox", { name: "Tools" }).count() === 0,
   "and offers no tools, which only a machine has");
// Its answer comes in pieces, as long as the check lets it.
await page.evaluate(() => {
  const real = window.fetch;
  window.asked = [];
  window.fetch = (url, init) => {
    if (!String(url).endsWith("/v1/chat/completions")) return real(url, init);
    window.asked.push(JSON.parse(init.body));
    if (window.asked.length === 2)
      return Promise.resolve(new Response(JSON.stringify({ error: {
        message: "the conversation is too long for it", code: "x" } }), { status: 400 }));
    const text = new TextEncoder();
    return Promise.resolve(new Response(new ReadableStream({ start(out) {
      window.says = (delta) => out.enqueue(text.encode(
        `data: ${JSON.stringify(delta.error ? delta : { choices: [{ delta }] })}\n\n`));
      window.ends = () => out.close();
    } })));
  };
});
const reply = (delta) => page.evaluate((delta) => window.says(delta), delta);
await field.fill("What is the capital of Australia?");
await field.press("Enter");
await page.waitForFunction(() => window.says);
await reply({ reasoning_content: "Sydney is larger, but" });
ok(await chat("Thinking… 0 s") && !(await dock.innerText()).includes("answer at once"),
   "it says that the model thinks, and for how long", await dock.innerText());
await page.evaluate(() => { const now = Date.now; Date.now = () => now() + 40_000; });
await reply({ reasoning_content: " the capital is another city" });
ok(await chat("Thinking… 40 s Many models can answer at once instead."),
   "after a long thought it says what can be done", await dock.innerText());
// A program that is busy with the answer may not say that it is there.
brains = [];
ok(await until(async () => await talk.count() === 0, 12000), "its server says nothing meanwhile");
await new Promise((r) => setTimeout(r, 5500));
await reply({ content: "**Canberra.**" });
ok(await chat("Canberra.") && !/Thinking|\*/.test(await dock.innerText()),
   "the conversation stays, and the answer comes, in bold where it says so",
   await dock.innerText());
brains = [{ ...brain, ready: true }];
await page.evaluate(() => window.ends());
ok(await until(async () => await talk.count() === 2, 12000), "it says that it is there again");
const first = (await page.evaluate(() => window.asked))[0];
ok(first.model === brain.ref && first.stream === true && !("tools" in first)
   && first.messages.length === 1, "the model was asked by its name", JSON.stringify(first));
await field.fill("And of Canada?");
await field.press("Enter");
ok(await chat("the conversation is too long for it"), "a refusal is said in its words",
   await dock.innerText());
const second = (await page.evaluate(() => window.asked))[1];
ok(second.messages.map((m) => m.content).join("|")
     === "What is the capital of Australia?|**Canberra.**|And of Canada?",
   "what was said before goes with the next question", JSON.stringify(second));
if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/local-chat.png` });
ok((await dock.getByRole("link", { name: /Open in Workbench/ }).getAttribute("href"))
     .includes(encodeURIComponent(brain.ref)), "the Workbench opens with the same model");
await page.getByTitle("Close this panel").click();
// One that gives embeddings cannot talk, and was offered for an agent session as well.
brains = [{ ...brain, ready: true, gives_embeddings: true }];
ok(await says("gives embeddings only") && await talk.count() === 0
   && await page.locator("td").getByRole("link", { name: "Workbench", exact: true }).count() === 0,
   "an embedding model is no one to talk to");
brains = [{ ...brain, ready: true }];

// 4. It fails.
runners = [{ ...runner, status: "failed", exit_code: 1, reason: "the file is damaged",
  log_tail: ["loading", "the file is damaged"] }];
brains = [];
ok(await says("the file is damaged"), "a start that failed says why");
await page.getByRole("button", { name: "Start again" }).click();
ok((await form.getByLabel(/^Model/).inputValue()) === FILE && await atOnce.isChecked(),
   "and can be tried again, with the same choices");
await page.keyboard.press("Escape");
await form.waitFor({ state: "detached" });
await page.getByRole("button", { name: "Remove", exact: true }).click();
ok(await until(() => sent.at(-1)[0] === "DELETE" && sent.at(-1)[1] === "/local-runners/lr_1"),
   "or taken from the list", JSON.stringify(sent.at(-1)));
runners = [];

// 5. Delete it.
await page.getByRole("button", { name: "On this computer", exact: true }).click();
await mine.getByRole("button", { name: "Delete" }).click();
const deleted = () => sent.some(([, path]) => path === `/models/local/${FILE}`);
ok((await form.innerText()).includes(FILE) && !deleted(), "deleting asks first");
await form.getByRole("button", { name: "Delete" }).click();
ok(await until(deleted), "and then does it");
models = [];
// Another part of the page was open meanwhile, and the list has to be asked for again.
await address.fill(`https://huggingface.co/${REPO}/blob/main/${FILE}`);
await look.click();
await row.waitFor();
ok(await until(async () => await row.getByRole("button", { name: "Download" }).count() === 1),
   "and it can be downloaded again", await row.innerText());

// 6. One that runs on another computer (Phase 567). A small server here is that
// computer, and everything else is real: the page, the backend and its question.
await page.unroute(`${BASE}/brains`);
const asked = [];
const box = http.createServer((request, response) => {
  asked.push([request.url, request.headers.authorization]);
  const known = request.headers.authorization === "Bearer the-key-of-it";
  response.writeHead(known ? 200 : 401, { "Content-Type": "application/json" });
  response.end(JSON.stringify(known ? { data: [{ id: "org/coder", max_model_len: 32768 }] } : {}));
});
await new Promise((r) => box.listen(0, "127.0.0.1", r));
const at = `http://127.0.0.1:${box.address().port}`;
await page.goto(`${BASE}/settings?tab=models#model-servers`, { waitUntil: "domcontentloaded" });
const servers = page.locator("#model-servers");
const add = servers.getByRole("button", { name: "Try and add" });
await servers.getByLabel("Address").fill(at);
ok(await add.isDisabled(), "a server needs a name");
await servers.getByLabel("Name").fill("my-box");
await add.click();
const card = async (text) => until(async () => (await servers.innerText()).includes(text));
ok(await card("The server wants a key"), "one that wants a key says so");
ok((await servers.getByLabel("Address").inputValue()) === at, "and what was typed stays");
await servers.getByLabel(/^Key/).fill("the-key-of-it");
await add.click();
ok(await card("Added. It serves org/coder."), "with the key it is added", await servers.innerText());
ok(await card("Models: org/coder"), "and listed with its models");
ok(!(await page.content()).includes("the-key-of-it"), "the key is not shown again");
await page.goto(`${BASE}/models`, { waitUntil: "domcontentloaded" });
ok(await says("your own server"), "its model is among those that can be used now");
await page.goto(`${BASE}/settings?tab=models#model-servers`, { waitUntil: "domcontentloaded" });
await servers.getByRole("button", { name: "Remove" }).click();
await form.getByRole("button", { name: "Remove it" }).click();
ok(await until(async () => !(await servers.innerText()).includes("my-box ")
   && await servers.locator("li").count() === 0), "and it can be removed");
box.close();

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall passed");
process.exit(fail.length ? 1 : 0);
