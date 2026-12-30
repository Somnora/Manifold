// What upload.mjs, upload-folder.mjs, job-files.mjs and files-panel.mjs share: a backend with one
// instance that is a real SSH server on this machine (support/ssh_backend.py), and a page on it.
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BACKEND = path.resolve(HERE, "../../../backend");
const fail = [];

export const ok = (cond, msg, got = "") => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}${cond || !got ? "" : `\n      got: ${got}`}`);
  if (!cond) fail.push(msg);
};

export const until = async (what, probe, ms = 60000) => {
  const end = Date.now() + ms;
  for (;;) {
    const value = await probe();
    if (value) return value;
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}`);
    await new Promise((r) => setTimeout(r, 50));
  }
};

// How far an upload has come on the instance, and not in the page: what the page
// has sent can still be on its way, on GitHub's machines 20 MB of it.
export const arrived = (folder, name) =>
  fs.statSync(path.join(folder, `${name}.part`), { throwIfNoEntry: false })?.size ?? 0;
// WRITE_BYTES in backend/app/uploads.py. The last write can have holes after a
// break, so an upload goes on this much before the end of what is there. That can
// be more than a check saw at the break: the write that was under way still ends.
export const LAST_WRITE = 8 * 1024 * 1024;

// Runs check({page, folder, tell, shot}) and ends the process with its result.
export async function withSshBackend(name, check) {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), `manifold-${name}-`));
  const port = await new Promise((resolve) => {
    const probe = net.createServer().listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
  const log = fs.openSync(path.join(folder, "backend.log"), "w");
  const backend = spawn(
    path.join(BACKEND, ".venv/bin/python"),
    [path.join(HERE, "ssh_backend.py"), String(port), folder],
    { cwd: BACKEND, stdio: ["pipe", "pipe", log], env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } },
  );
  let said = "";
  backend.stdout.on("data", (part) => (said += part));
  let browser;
  try {
    await until("the backend", () => {
      if (backend.exitCode !== null) {
        throw new Error(`the backend ended:\n${fs.readFileSync(path.join(folder, "backend.log"), "utf8").slice(-2000)}`);
      }
      return said.includes("ready ");
    });
    browser = await chromium.launch();
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
    page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
    await check({
      page, folder, base: `http://127.0.0.1:${port}`,
      tell: (word) => backend.stdin.write(`${word}\n`),
      shot: async (what) => {
        if (process.env.SHOTS) await page.screenshot({ path: path.join(process.env.SHOTS, `${name}-${what}.png`) });
      },
    });
  } catch (err) {
    ok(false, `the check broke off: ${err.message}`);
  } finally {
    await browser?.close();
    backend.stdin.end();
    await until("the backend to end", () => backend.exitCode !== null, 15000).catch(() => backend.kill("SIGKILL"));
    if (fail.length) console.log(fs.readFileSync(path.join(folder, "backend.log"), "utf8").slice(-3000));
    fs.rmSync(folder, { recursive: true, force: true });
  }
  console.log(fail.length ? `${fail.length} FAILED` : "all checks passed");
  process.exit(fail.length ? 1 : 0);
}
