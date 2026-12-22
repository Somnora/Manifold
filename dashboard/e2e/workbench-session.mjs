// End-to-end check of a REAL Workbench session: a person allows a folder,
// picks where commands run, starts an agent on it, approves a command, watches
// it finish, and is told why it stops when it gets stuck.
//
// The other Workbench check (harness-workbench.mjs) runs against mock mode,
// where local sessions are refused, so it can only show that pages render.
// This one starts its own backend in real mode and its own model server:
//
//   cd backend && uv sync            # once: the backend runs from its .venv
//   cd dashboard && npm run build    # the backend serves out/
//   npm i --no-save playwright && node e2e/workbench-session.mjs
//
// Nothing outside a temporary folder is read or written, and nothing can be
// spent: the backend gets a home folder of its own and an environment
// holding only what is listed in startBackend(), so it sees no cloud keys.
// The model is a scripted server on a free loopback port. Docker is a script
// that only says whether it is running, so the run is the same with or
// without a real one (tests/test_harness_docker_real.py runs that).
//
// Set SHOTS=<folder> to keep screenshots, CHROME_BIN to choose the browser.
import { chromium } from "playwright";
import { execFileSync, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const BACKEND = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../backend",
);
const TOKEN = randomBytes(24).toString("hex");
const MODEL = "scripted-coder";
const BUG = "return a - b";
const CHECK = "sh check.sh";

const failed = [];
const ok = (cond, msg, extra = "") => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}${cond || !extra ? "" : `\n      got: ${extra}`}`);
  if (!cond) failed.push(msg);
};
const squash = (text) => text.replace(/\s+/g, " ").trim();

async function until(what, probe, ms = 20000) {
  const end = Date.now() + ms;
  for (;;) {
    const value = await probe();
    if (value) return value;
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 100));
  }
}

const freePort = () =>
  new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });

// -- the scripted model ------------------------------------------------------------

// What the model does, by a word in the person's newest message. Each entry
// is one reply: [tool, arguments], or text, which ends the run.
const SCRIPTS = {
  "Fix the bug": [
    ["read_file", { path: "calc.py" }],
    ["edit_file", { path: "calc.py", old_text: BUG, new_text: "return a + b" }],
    ["run_shell", { command: CHECK }],
    "Fixed add() in calc.py. The check passes.",
  ],
  "Tidy up": Array(40).fill([
    "edit_file",
    { path: "calc.py", old_text: "TEXT THAT IS NOT THERE", new_text: "x" },
  ]),
  "Leave it": ["Leaving calc.py as it is."],
  // The first reply only writes its call as text. Nothing has run by the next
  // request, so the model sends the same text again.
  "Look again": ['read_file {"path": "calc.py"}', "calc.py holds one function, add()."],
};
const requests = [];

function nextStep(messages) {
  const said = (m) => (typeof m.content === "string" ? m.content : JSON.stringify(m.content));
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role !== "user") continue;
    const script = Object.keys(SCRIPTS).find((word) => said(messages[i]).includes(word));
    if (!script) continue;
    const done = messages.slice(i + 1).filter((m) => m.role === "tool").length;
    return SCRIPTS[script][done] ?? "Done.";
  }
  return "Hello.";
}

function startModel(port) {
  const server = http.createServer((req, res) => {
    if (req.method === "GET") {
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ object: "list", data: [{ id: MODEL, object: "model" }] }));
      return;
    }
    let raw = "";
    req.on("data", (part) => (raw += part));
    req.on("end", () => {
      const body = JSON.parse(raw);
      requests.push(body);
      const step = nextStep(body.messages);
      const isText = typeof step === "string";
      const delta = isText
        ? { role: "assistant", content: step }
        : {
            role: "assistant",
            tool_calls: [{
              index: 0,
              id: `call_${requests.length}`,
              type: "function",
              function: { name: step[0], arguments: JSON.stringify(step[1]) },
            }],
          };
      // A believable count: the harness compares it with its own estimate.
      const prompt = Math.ceil(raw.length / 4);
      const chunk = (choice, usage) =>
        `data: ${JSON.stringify({
          id: "x", object: "chat.completion.chunk", model: MODEL,
          choices: [{ index: 0, ...choice }], ...(usage ? { usage } : {}),
        })}\n\n`;
      res.setHeader("content-type", "text/event-stream");
      res.write(chunk({ delta, finish_reason: null }));
      res.write(chunk(
        { delta: {}, finish_reason: isText ? "stop" : "tool_calls" },
        { prompt_tokens: prompt, completion_tokens: 20, total_tokens: prompt + 20 },
      ));
      res.end("data: [DONE]\n\n");
    });
  });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () => resolve(server)));
}

// -- the backend --------------------------------------------------------------------

// A `docker` whose daemon runs once the file `running` exists beside it.
function fakeDocker(home) {
  const bin = path.join(home, "bin");
  fs.mkdirSync(bin);
  fs.writeFileSync(
    path.join(bin, "docker"),
    '#!/bin/sh\n[ "$1" = info ] && [ -e "${0%/*}/running" ]\n',
    { mode: 0o755 },
  );
  return bin;
}

function startBackend(port, modelPort, home) {
  const data = path.join(home, "manifold-data");
  fs.mkdirSync(data);
  fs.writeFileSync(path.join(data, "config.yaml"), [
    "hub:",
    "  local_endpoints:",
    `    - { name: e2e, base_url: "http://127.0.0.1:${modelPort}/v1" }`,
    "",
  ].join("\n"));
  const log = fs.openSync(path.join(home, "backend.log"), "w");
  return spawn(
    path.join(BACKEND, ".venv/bin/python"),
    ["-m", "uvicorn", "app.main:create_default_app", "--factory",
     "--host", "127.0.0.1", "--port", String(port), "--log-level", "warning"],
    {
      cwd: BACKEND,
      stdio: ["ignore", log, log],
      env: {
        PATH: `${path.join(home, "bin")}:${process.env.PATH}`,
        TMPDIR: process.env.TMPDIR ?? "/tmp",
        LANG: process.env.LANG ?? "C.UTF-8",
        HOME: home,
        MANIFOLD_DATA_DIR: data,
        MANIFOLD_API_TOKEN: TOKEN,
        MANIFOLD_NO_BREADCRUMB: "1",
        MANIFOLD_PORT: String(port),
      },
    },
  );
}

function makeRepo(home) {
  const repo = path.join(home, "code", "calc");
  fs.mkdirSync(repo, { recursive: true });
  fs.writeFileSync(path.join(repo, "calc.py"), `def add(a, b):\n    ${BUG}\n`);
  fs.writeFileSync(path.join(repo, "check.sh"), 'grep "a + b" calc.py && echo "check passed"\n');
  const git = (...args) => execFileSync("git", ["-C", repo, ...args], { stdio: "ignore" });
  git("init", "-q");
  git("add", ".");
  git("-c", "user.name=e2e", "-c", "user.email=e2e@example.invalid",
      "-c", "commit.gpgsign=false", "commit", "-qm", "start");
  return repo;
}

// -- the run ----------------------------------------------------------------------------

const home = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "manifold-e2e-")));
const repo = makeRepo(home);
const dockerBin = fakeDocker(home);
const [port, modelPort] = [await freePort(), await freePort()];
const BASE = `http://127.0.0.1:${port}`;
const model = await startModel(modelPort);
const backend = startBackend(port, modelPort, home);
let browser = null;
let page = null;
const pageErrors = [];

const call = async (method, url, body) => {
  const res = await fetch(BASE + url, {
    method,
    headers: { Authorization: `Bearer ${TOKEN}`, "content-type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  return { status: res.status, body: await res.json() };
};
const shot = async (name) => {
  if (process.env.SHOTS) await page.screenshot({ path: path.join(process.env.SHOTS, `${name}.png`) });
};

async function run() {
  await until("the backend", async () => {
    if (backend.exitCode !== null) throw new Error("the backend exited before it was up");
    return fetch(`${BASE}/health`).then((r) => r.ok, () => false);
  }, 60000);
  try {
    browser = await chromium.launch(
      process.env.CHROME_BIN ? { executablePath: process.env.CHROME_BIN } : {});
  } catch {
    browser = await chromium.launch({ channel: "chrome" });
  }
  page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
  page.setDefaultTimeout(15000);
  page.on("pageerror", (e) => pageErrors.push(e.message));

  // 1. A folder nobody allowed: refused, and the form says how to allow it.
  await page.goto(`${BASE}/workbench/?token=${TOKEN}`, { waitUntil: "domcontentloaded" });
  await page.getByTestId("new-workbench-session-btn").click();
  const form = page.getByRole("dialog");
  await form.getByLabel("Model Ref / Alias").fill(`local:e2e/${MODEL}`);
  await form.getByRole("combobox", { name: /^Workspace/ }).selectOption("local");
  await form.getByLabel("Folder on this machine").fill(repo);
  await form.getByLabel("First Prompt (optional)").fill("Fix the bug in calc.py");

  // Where commands run: Docker is offered once it is there, and picking this
  // computer instead is what this session gets.
  const inDocker = form.getByRole("radio", { name: /In a Docker container/ });
  const onThisComputer = form.getByRole("radio", { name: /Directly on this computer/ });
  await form.getByText("Not available: docker info exited 1").waitFor();
  ok(await inDocker.isDisabled() && await onThisComputer.isChecked(),
     "without Docker, commands run on this computer");
  await shot("0-no-docker");
  fs.writeFileSync(path.join(dockerBin, "running"), "");
  await form.getByRole("button", { name: "Check again" }).click();
  const image = form.getByLabel(/^Docker image/);
  await image.waitFor();
  ok(await inDocker.isChecked() && (await image.getAttribute("placeholder")) === "python:3.12-slim",
     "with Docker, it is what a session gets, and the image is named");
  await onThisComputer.check();
  ok(await image.count() === 0, "an image is asked for only with Docker");

  await form.getByText("Agents may not work in this folder yet.").waitFor();
  ok(squash(await form.innerText()).includes("Agents working there can read every file"),
     "the form says what allowing a folder means");
  await form.getByRole("button", { name: "Create Session" }).click();
  await form.getByText("Local workspaces are off: allow a folder in Settings").waitFor();
  ok((await call("GET", "/harness/sessions")).body.sessions.length === 0,
     "no session starts in a folder nobody allowed");
  await shot("1-not-allowed");

  // 2. Allow it on the spot and start.
  await form.getByRole("button", { name: "Allow this folder" }).click();
  await form.getByText("Agents may not work in this folder yet.").waitFor({ state: "detached" });
  await form.getByRole("button", { name: repo, exact: true }).waitFor();
  await shot("2-allowed");
  await form.getByRole("button", { name: "Create Session" }).click();
  await form.waitFor({ state: "detached" });

  // 3. The agent reads and edits by itself, and asks before the command.
  const approve = page.getByRole("button", { name: "Approve", exact: true });
  await approve.waitFor();
  await page.getByText(`$ ${CHECK}`).first().waitFor();
  ok(!fs.readFileSync(path.join(repo, "calc.py"), "utf8").includes(BUG),
     "the edit was made without asking");
  const [session] = (await call("GET", "/harness/sessions")).body.sessions;
  ok(session.sandbox === "host", "the session runs where the person picked", session.sandbox);
  const view = async () => (await call("GET", `/harness/sessions/${session.id}`)).body;
  const results = async () => (await view()).turns.filter((t) => t.role === "tool");
  ok((await results()).length === 2, "the command waits for the person");
  const stream = page.getByTestId("session-stream");
  const atTheEnd = () => stream.evaluate(
    (el) => el.scrollHeight - el.scrollTop - el.clientHeight < 80);
  await until("the newest turn above the approval card", atTheEnd, 5000);
  await shot("3-asks");
  await approve.click();
  await page.getByText("Fixed add() in calc.py. The check passes.").first().waitFor();
  await until("the run to end", async () => (await view()).status === "completed");
  const check = (await results())[2];
  ok(check.content.includes("check passed"), "the approved command ran", check.content);
  ok(await page.getByTestId("session-stop").count() === 0,
     "a finished run shows no stop message");
  await shot("4-finished");

  // 4. A model that repeats one failing call is stopped, and the page says why.
  const composer = page.getByPlaceholder(/Send a coding task/);
  await composer.fill("Tidy up calc.py");
  await composer.press("Enter");
  const stop = page.getByTestId("session-stop");
  await stop.waitFor();
  const why = squash(await stop.innerText());
  ok(why.includes("it kept repeating a call that fails") &&
     why.includes("The model sent the same edit_file call 6 times") &&
     why.includes("Send a message saying what to try instead"),
     "the page says why the run stopped and what to do", why);
  const newest = JSON.stringify(requests.at(-1).messages.at(-1));
  ok(newest.includes("You have sent the same edit_file call 5 times"),
     "the model was told before the run was stopped", newest.slice(-400));
  await until("the newest turn above the stop message", atTheEnd, 5000);
  ok(true, "the conversation follows the newest turn");
  await shot("5-stuck");
  await stream.hover();
  await page.mouse.wheel(0, -600);
  await page.getByRole("button", { name: /Jump to latest/ }).waitFor();
  await new Promise((r) => setTimeout(r, 1000));
  ok(!(await atTheEnd()), "scrolling up stops the following");

  // 5. A message gets it going again and the stop message goes away.
  await composer.fill("Leave it then");
  await composer.press("Enter");
  await page.getByText("Leaving calc.py as it is.").first().waitFor();
  await stop.waitFor({ state: "detached" });
  ok((await view()).status === "completed", "a message continues a stopped run");
  await until("the newest turn after sending a message", atTheEnd, 5000);

  // 6. A call written as text: the model is told that nothing ran, the call
  // it sends again runs, and the page says whose words that note is.
  await composer.fill("Look again at calc.py");
  await composer.press("Enter");
  await page.getByText("calc.py holds one function, add().").first().waitFor();
  const note = stream.locator("div", { hasText: /^note from Manifold to the model/ }).last();
  await note.waitFor();
  ok(squash(await stream.innerText()).includes(
       "Nothing in your last reply was run. It holds a call to read_file written as text"),
     "the page shows what the model was told");
  ok((await results()).at(-1).content.includes("def add(a, b)"),
     "the call it sent again ran");
  await shot("6-call-as-text");

  // 7. Settings lists the folder; removing it closes the session's folder.
  await page.goto(`${BASE}/settings/`, { waitUntil: "domcontentloaded" });
  const card = page.locator("#local-folders");
  await card.getByText(repo, { exact: true }).waitFor();
  await card.scrollIntoViewIfNeeded();
  await shot("7-settings");
  await card.getByRole("button", { name: `Stop allowing ${repo}` }).click();
  await card.getByText("No folder is allowed yet").waitFor();
  ok(true, "Settings lists the folder and removes it");
  await page.goto(`${BASE}/workbench/`, { waitUntil: "domcontentloaded" });
  await page.getByText(session.title).first().click();
  await composer.fill("Fix the bug again");
  await composer.press("Enter");
  await page.getByText(/cannot continue: Local workspaces are off/).first().waitFor();
  ok(true, "a session in a removed folder is refused, with the reason");
  await shot("7-removed-folder");

  // 8. And back, typed in Settings this time.
  await page.goto(`${BASE}/settings/`, { waitUntil: "domcontentloaded" });
  await card.getByLabel("Folder to allow").fill(home);
  await card.getByRole("button", { name: "Allow folder" }).click();
  await card.getByText("can never be a workspace").waitFor();
  ok(true, "Settings shows why a folder is refused");
  await card.getByLabel("Folder to allow").fill(repo);
  await card.getByRole("button", { name: "Allow folder" }).click();
  await card.getByRole("button", { name: `Stop allowing ${repo}` }).waitFor();
  ok(true, "a folder typed in Settings is allowed");

  // 9. A session in Docker with an image of its own, remembered for the next.
  await page.goto(`${BASE}/workbench/`, { waitUntil: "domcontentloaded" });
  const newSession = page.getByTestId("new-workbench-session-btn");
  await newSession.click();
  ok(await until("the last choice", () => onThisComputer.isChecked()),
     "the form remembers this computer was picked");
  await inDocker.check();
  await image.fill("node:22 --privileged");
  await form.getByRole("button", { name: "Create Session" }).click();
  await form.getByText("is not a Docker image name").waitFor();
  await image.fill("node:22");
  // The form at its tallest, in a window shorter than it: all of it can be
  // scrolled to (a centred dialog used to lose its top).
  await page.setViewportSize({ width: 1280, height: 640 });
  const edges = (toEnd) => form.evaluate((el, toEnd) => {
    el.scrollTop = toEnd ? el.scrollHeight : 0;
    const box = el.querySelector("form").getBoundingClientRect();
    return { top: Math.round(box.top), bottom: Math.round(box.bottom), window: window.innerHeight };
  }, toEnd);
  const [up, down] = [await edges(false), await edges(true)];
  await shot("9-docker-short-window");
  ok(up.bottom > up.window && up.top >= 0 && down.bottom <= down.window,
     "in a short window the whole form can be scrolled to", JSON.stringify({ up, down }));
  await page.setViewportSize({ width: 1500, height: 950 });
  await shot("9-docker");
  await form.getByRole("button", { name: "Create Session" }).click();
  await form.waitFor({ state: "detached" });
  await page.getByText(/sandbox: docker \(node:22\)/).waitFor();
  ok(true, "the session says which image its commands run in");
  await newSession.click();
  await image.waitFor();
  ok(await inDocker.isChecked() && (await image.inputValue()) === "node:22",
     "the form remembers the image");
}

try {
  await run();
} catch (err) {
  ok(false, `the script ran to the end: ${err.message.split("\n")[0]}`);
  if (page) await shot("error");
  const log = fs.readFileSync(path.join(home, "backend.log"), "utf8").trim();
  if (log) console.log(`--- the backend's log, last lines ---\n${log.split("\n").slice(-30).join("\n")}`);
} finally {
  await browser?.close();
  if (backend.exitCode === null) {
    const gone = new Promise((resolve) => backend.once("exit", resolve));
    backend.kill("SIGTERM");
    await Promise.race([gone, new Promise((r) => setTimeout(r, 10000))]);
    if (backend.exitCode === null) backend.kill("SIGKILL");
  }
  model.close();
  model.closeAllConnections();
  fs.rmSync(home, { recursive: true, force: true });
}
ok(pageErrors.length === 0, "no page errors", pageErrors.join(" | "));
console.log(failed.length ? `\n${failed.length} check(s) failed` : "\nall checks passed");
process.exit(failed.length ? 1 : 0);
