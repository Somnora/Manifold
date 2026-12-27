// A shell that outlives its socket, proven from the browser side.
//
//   MANIFOLD_MOCK=1 MANIFOLD_DATA_DIR=$(mktemp -d) \
//     uv run uvicorn app.main:create_default_app --factory --port 8033
//   NEXT_PUBLIC_API_URL=http://127.0.0.1:8033 npm run build
//   python3 e2e/serve-export.py 3000
//   SITE=http://127.0.0.1:3000 node e2e/terminal-reconnect.mjs
//
// Port 3000 exactly (the backend's WS origin allowlist is localhost only),
// and playwright must be resolvable by node. See poll-pileup.mjs.
//
// WHAT THIS CATCHES. Phase 91 taught the backend to park a shell for 8 hours
// after its socket dropped, so a frozen tab would stop costing an agent
// session. Nothing ever went back for it: onclose set status "closed" and
// that was the end of the panel's involvement. The grace window was real and
// entirely invisible - the user still saw a dead rectangle, still killed the
// tab, and still lost the conversation the parked shell was holding.
//
// TWO DELIBERATE CHOICES, both about honesty rather than convenience:
//
// ?renderer=dom, because the WebGL renderer draws glyphs on a canvas and
// leaves nothing to read. The escape hatch already existed for diagnosis.
// What is asserted is the SHELL's output, which is renderer-independent.
//
// The socket is closed from the page rather than by unplugging anything.
// Playwright's offline switch does not reach loopback (measured: the socket
// stayed open and every assertion here passed vacuously), and a laptop that
// sleeps sends no close frame either. From both the panel's side and the
// backend's, a socket that stops is a socket that stops. Chrome's own
// network detection is not this repo's code and is not retested here.
//
// The last section stubs nothing at all: `exit` really ends the shell, the
// backend really answers 4410, and the panel really has to stay closed.
import { chromium } from "playwright";

const SITE = process.env.SITE || "http://127.0.0.1:3000";
const fail = [];
const ok = (c, m) => { console.log(`${c ? "PASS" : "FAIL"}  ${m}`); if (!c) fail.push(m); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const count = (hay, needle) => hay.split(needle).length - 1;

const b = await chromium.launch();
const ctx = await b.newContext({ viewport: { width: 1440, height: 1000 } });
const p = await ctx.newPage();
p.on("pageerror", (e) => ok(false, `page error: ${e.message}`));

// Every socket the page opens, so the reconnect can be observed as a fact
// (a SECOND socket exists) rather than inferred from a status word.
await p.addInitScript(() => {
  const Real = window.WebSocket;
  window.__sockets = [];
  window.WebSocket = function (...a) {
    const s = new Real(...a);
    window.__sockets.push(s);
    return s;
  };
  window.WebSocket.prototype = Real.prototype;
  Object.assign(window.WebSocket, Real);
});

const statusOf = async () => (
  await p.locator("text=/^(open|closed|connecting|reconnecting)$/")
    .first().innerText().catch(() => "")
).trim();
const until = async (look, ms = 15000) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await look()) return true;
    await sleep(100);
  }
  return false;
};
const waitForStatus = (want, ms) => until(async () => await statusOf() === want, ms);
const screen = async () => (
  await p.locator(".xterm-rows").first().innerText().catch(() => "")
).replace(/\s+/g, " ");
const type = async (s) => {
  // xterm listens on a hidden textarea; clicking the canvas is not enough.
  await p.locator("textarea.xterm-helper-textarea").first().focus();
  await p.keyboard.type(s);
};
const socketCount = () => p.evaluate(() => window.__sockets.length);

await p.goto(`${SITE}/?renderer=dom`, { waitUntil: "domcontentloaded" });
await sleep(2500);

// -- 1. a local shell, running -----------------------------------------------
await p.getByRole("button", { name: /open local terminal/i }).click();
ok(await waitForStatus("open", 20000), "the local shell connects");
ok(await socketCount() === 1, "exactly one socket so far");

// Phase 91 fed the replacement notice on every new session id, so a tab that
// had never had a shell opened to "The previous shell for this session had
// ended" - a false report of lost work on the screen whose job is honest
// reporting of lost work. Sessions live in the backend's memory, so this
// wants a freshly started one; CI always has that.
ok(
  !(await screen()).includes("previous shell"),
  "a brand-new tab is not told it lost a shell it never had",
);

// A marker only this run could have produced, so its survival below cannot be
// a coincidence, a cached frame, or another run's shell.
const marker = `mfld-${process.pid}-${process.hrtime.bigint() % 100000n}`;
// What is typed before a slow shell shows its prompt is shown twice. It has
// answered once when the sum is there, and what comes then is shown once.
await type("echo up-$((40+2))\n");
ok(await until(async () => (await screen()).includes("up-42"), 30000), "its shell is up");
await type(`echo ${marker}\n`);
await until(async () => count(await screen(), marker) === 2, 15000);
const before = await screen();
ok(before.includes(marker), `the shell ran a command (${marker})`);
const echoes = count(before, marker);      // the typed line + its output

// -- 2. the socket stops, the way a sleeping laptop stops it -----------------
await p.evaluate(() => window.__sockets[window.__sockets.length - 1].close());

// The old behavior in one assertion. Sampled continuously rather than once,
// because the recovery is fast and a single late look would miss a "closed"
// that flashed - and a panel that declares the shell dead has already told
// the user to kill the tab, however quickly it changes its mind after.
const seen = new Set();
const watched = Date.now() + 4000;
while (Date.now() < watched) {
  seen.add(await statusOf());
  await sleep(100);
}
ok(!seen.has("closed"), `never reports the shell closed (saw: ${[...seen].join(", ")})`);

// -- 3. it goes back for the shell on its own --------------------------------
ok(await waitForStatus("open", 30000), "it reattaches without a refresh");
ok(await socketCount() >= 2, "a second socket was opened by the panel itself");

// -- 4. and it is the SAME shell, exactly once -------------------------------
// A reconnect that started a fresh shell looks identical in the status line
// and loses everything the user cared about. A reconnect that forgot to
// reset the terminal paints the whole session a second time.
const after = await screen();
ok(after.includes(marker), "the scrollback from before the drop is still there");
ok(
  count(after, marker) === echoes,
  `the replay did not duplicate the session (${echoes} before, ${count(after, marker)} after)`,
);
const live = `${marker}-live`;
await type(`echo ${live}\n`);
await sleep(2500);
ok((await screen()).includes(live), "and the reattached shell still takes input");

// -- 5. a shell that really ended stays ended --------------------------------
// Nothing stubbed: the backend closes with 4410 and the panel must not come
// back. Getting this wrong would resurrect a shell on every `exit`, and two
// tabs on one session would trade it forever.
const beforeExit = await socketCount();
await type("exit\n");
ok(await waitForStatus("closed", 20000), "an exited shell reports closed");
await sleep(6000);                          // several backoffs' worth
ok(await statusOf() === "closed", "and stays closed rather than reconnecting");
ok(
  await socketCount() === beforeExit,
  "no socket was opened after the shell ended",
);
// Nor when somebody looks at another tab and comes back (Phase 254: it did).
await p.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
await sleep(1500);
ok(await socketCount() === beforeExit && await statusOf() === "closed",
  "not even after a look at another tab");

// -- 6. a backend that answers, and says no (Phase 254) ----------------------
// It accepts a socket before it refuses it, so that the page can read why.
// The panel took that for a connection: it emptied the screen, and tried again
// every half second.
await p.close();
const ctx2 = await b.newContext({ viewport: { width: 1440, height: 1000 } });
const q = await ctx2.newPage();
q.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
let answer = null;                          // null: the backend's own
let asked = 0;
const open = new Set();
await q.routeWebSocket(/\/terminal/, (ws) => {
  asked += 1;
  if (answer) {
    const no = answer;
    setTimeout(() => ws.close(no), 50);     // it was open for a moment
    return;
  }
  ws.connectToServer();
  open.add(ws);
});
const drop = async () => {
  asked = 0;
  for (const ws of open) await ws.close({ code: 1001 });
  open.clear();
};
const statusQ = async () => (
  await q.locator("text=/^(open|closed|connecting|reconnecting)$/")
    .first().innerText().catch(() => "")
).trim();
const screenQ = async () => (
  await q.locator(".xterm-rows").first().innerText().catch(() => "")
).replace(/\s+/g, " ");

await q.goto(`${SITE}/?renderer=dom`, { waitUntil: "domcontentloaded" });
await sleep(1500);
await q.getByRole("button", { name: /open local terminal/i }).click();
ok(await until(async () => await statusQ() === "open"), "a second shell connects");
const word = `keep-${process.pid}`;
await until(async () => (await screenQ()).length > 1);
await q.locator("textarea.xterm-helper-textarea").first().focus();
await q.keyboard.type("echo up-$((40+2))\n");
ok(await until(async () => (await screenQ()).includes("up-42"), 30000), "its shell is up too");
await q.keyboard.type(`echo ${word}\n`);
ok(await until(async () => count(await screenQ(), word) === 2), "and answers");

// Somebody writes in another box meanwhile, and keeps the keyboard.
await q.evaluate(() => {
  const box = document.createElement("input");
  box.id = "elsewhere";
  document.body.prepend(box);
  box.focus();
});
answer = { code: 4503, reason: "No SSH connection to this machine now." };
await drop();
const said = new Set();
const stop = Date.now() + 5000;
while (Date.now() < stop) { said.add(await statusQ()); await sleep(40); }
ok(count(await screenQ(), word) === 2, "what was on the screen stays there");
ok(!said.has("open"), `it does not say open in between (saw: ${[...said].join(", ")})`);
ok(await q.evaluate(() => document.activeElement?.id) === "elsewhere",
  "and it does not take the keyboard");
ok(asked >= 2 && asked <= 5, `it waits longer each time (${asked} times in 5 s)`);
ok(await q.getByText("No SSH connection to this machine now.").isVisible(), "and says why");

answer = null;
ok(await until(async () => await statusQ() === "open"), "it is back when the machine is");
ok(await until(async () => count(await screenQ(), word) === 2), "with the same shell, once");
ok(!await q.getByText("No SSH connection to this machine now.").isVisible(), "the reason is gone");

// -- 7. the token is not accepted any more -----------------------------------
answer = { code: 4401 };
await drop();
ok(await until(() => q.getByText("API token required").isVisible(), 6000),
  "a refused token is asked for");
await sleep(3000);
ok(await statusQ() === "closed" && asked === 1, `and not tried again (${asked} times)`);
ok(count(await screenQ(), word) === 2, "the screen is as it was");
answer = null;
if (await q.getByText("API token required").isVisible()) {
  await q.getByPlaceholder("paste the API token").fill("a-new-one");
  await q.getByRole("button", { name: "Unlock" }).click();
}
ok(await until(async () => await statusQ() === "open"
  && count(await screenQ(), word) === 2), "with a new token the same shell is back");

// -- 8. the backend's own words about a machine it has no connection to ------
await q.evaluate(() => sessionStorage.setItem("manifold-dock", JSON.stringify({
  sessions: [{ id: "t-none", kind: "instance", instanceId: "i-none", label: "none" }],
  active: "t-none", open: true })));
asked = 0;
await q.reload({ waitUntil: "domcontentloaded" });
ok(await until(() => q.getByText(/no connection to this machine/i).isVisible()),
  "a tab of a machine that is not there says so");
await sleep(3000);
ok(await statusQ() !== "open" && asked <= 5, `calmly (${asked} times)`);

await b.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall checks passed");
process.exit(fail.length ? 1 : 0);
