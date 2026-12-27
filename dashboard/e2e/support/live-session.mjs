// What a check of a REAL Workbench session needs around it: a backend of its
// own in real mode, a scripted model server, a throwaway repository and a
// browser. Used by workbench-session.mjs and swarm-session.mjs.
//
// Nothing outside a temporary folder is read or written, and nothing can be
// spent: the backend gets a home folder of its own and an environment
// holding only what is listed in startBackend(), so it sees no cloud keys.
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
  "../../../backend",
);

const failed = [];
export const ok = (cond, msg, extra = "") => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}${cond || !extra ? "" : `\n      got: ${extra}`}`);
  if (!cond) failed.push(msg);
};

export const squash = (text) => text.replace(/\s+/g, " ").trim();

export async function until(what, probe, ms = 20000) {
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

// An OpenAI-style model server. `answer(body)` gives the reply to one chat
// request: text, [tool, arguments], a list of such calls, { text, until } for
// text whose end comes only when the promise `until` is kept, or
// { status, error } for a request the server refuses.
function startModel(port, models, answer) {
  const requests = [];
  const server = http.createServer((req, res) => {
    if (req.method === "GET") {
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({
        object: "list", data: models.map((id) => ({ id, object: "model" })),
      }));
      return;
    }
    let raw = "";
    req.on("data", (part) => (raw += part));
    req.on("end", () => {
      const body = JSON.parse(raw);
      requests.push(body);
      const reply = answer(body);
      const step = reply.until ? reply.text : reply;
      if (step.error) {
        res.writeHead(step.status, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: step.error } }));
        return;
      }
      const isText = typeof step === "string";
      const calls = isText ? [] : Array.isArray(step[0]) ? step : [step];
      const delta = isText
        ? { role: "assistant", content: step }
        : {
            role: "assistant",
            tool_calls: calls.map(([name, args], index) => ({
              index,
              id: `call_${requests.length}_${index}`,
              type: "function",
              function: { name, arguments: JSON.stringify(args) },
            })),
          };
      // A believable count: the harness compares it with its own estimate.
      const prompt = Math.ceil(raw.length / 4);
      const chunk = (choice, usage) =>
        `data: ${JSON.stringify({
          id: "x", object: "chat.completion.chunk", model: body.model,
          choices: [{ index: 0, ...choice }], ...(usage ? { usage } : {}),
        })}\n\n`;
      res.setHeader("content-type", "text/event-stream");
      res.write(chunk({ delta, finish_reason: null }));
      Promise.resolve(reply.until).then(() => {
        res.write(chunk(
          { delta: {}, finish_reason: isText ? "stop" : "tool_calls" },
          { prompt_tokens: prompt, completion_tokens: 20, total_tokens: prompt + 20 },
        ));
        res.end("data: [DONE]\n\n");
      });
    });
  });
  return new Promise((resolve) =>
    server.listen(port, "127.0.0.1", () => resolve({ server, requests })));
}

function startBackend({ port, modelPort, home, token }) {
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
        MANIFOLD_API_TOKEN: token,
        MANIFOLD_NO_BREADCRUMB: "1",
        MANIFOLD_PORT: String(port),
      },
    },
  );
}

// `files` in a new repository with one commit. `git(...)` runs in it and
// returns what git printed.
function makeRepo(home, files) {
  const repo = path.join(home, "code", "calc");
  fs.mkdirSync(repo, { recursive: true });
  for (const [name, text] of Object.entries(files)) {
    fs.writeFileSync(path.join(repo, name), text);
  }
  const git = (...args) =>
    execFileSync("git", ["-C", repo, ...args], { stdio: ["ignore", "pipe", "ignore"] })
      .toString();
  git("init", "-q");
  git("add", ".");
  git("-c", "user.name=e2e", "-c", "user.email=e2e@example.invalid",
      "-c", "commit.gpgsign=false", "commit", "-qm", "start");
  return { repo, git };
}

// Sets everything up, calls run(place) and takes everything down again.
// Never returns: the process ends with 1 when a check failed.
//   files:   the repository's files
//   models:  the names the model server lists
//   answer:  see startModel
//   docker:  a script to stand in for `docker` (default: it is not running)
export async function check({ files, models, answer, docker = "#!/bin/sh\nexit 1\n" }, run) {
  const home = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "manifold-e2e-")));
  const token = randomBytes(24).toString("hex");
  const { repo, git } = makeRepo(home, files);
  const bin = path.join(home, "bin");
  fs.mkdirSync(bin);
  fs.writeFileSync(path.join(bin, "docker"), docker, { mode: 0o755 });
  const [port, modelPort] = [await freePort(), await freePort()];
  const base = `http://127.0.0.1:${port}`;
  const model = await startModel(modelPort, models, answer);
  const backend = startBackend({ port, modelPort, home, token });
  const pageErrors = [];
  let browser = null;
  const place = {
    home, repo, git, bin, base, token,
    data: path.join(home, "manifold-data"),
    requests: model.requests,
    page: null,
    call: async (method, url, body) => {
      const res = await fetch(base + url, {
        method,
        headers: { Authorization: `Bearer ${token}`, "content-type": "application/json" },
        body: body ? JSON.stringify(body) : undefined,
      });
      return { status: res.status, body: await res.json() };
    },
    shot: async (name) => {
      if (process.env.SHOTS) {
        await place.page.screenshot({ path: path.join(process.env.SHOTS, `${name}.png`) });
      }
    },
  };
  try {
    await until("the backend", async () => {
      if (backend.exitCode !== null) throw new Error("the backend exited before it was up");
      return fetch(`${base}/health`).then((r) => r.ok, () => false);
    }, 60000);
    try {
      browser = await chromium.launch(
        process.env.CHROME_BIN ? { executablePath: process.env.CHROME_BIN } : {});
    } catch {
      browser = await chromium.launch({ channel: "chrome" });
    }
    place.page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
    place.page.setDefaultTimeout(15000);
    place.page.on("pageerror", (e) => pageErrors.push(e.message));
    await run(place);
  } catch (err) {
    ok(false, `the script ran to the end: ${err.message.split("\n")[0]}`);
    if (place.page) await place.shot("error");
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
    model.server.close();
    model.server.closeAllConnections();
    fs.rmSync(home, { recursive: true, force: true });
  }
  ok(pageErrors.length === 0, "no page errors", pageErrors.join(" | "));
  console.log(failed.length ? `\n${failed.length} check(s) failed` : "\nall checks passed");
  process.exit(failed.length ? 1 : 0);
}
