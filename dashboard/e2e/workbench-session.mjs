// End-to-end check of a REAL Workbench session: a person allows a folder,
// picks where commands run, starts an agent on it, approves a command, watches
// it finish, and is told why it stops when it gets stuck. Then a session with an
// external MCP server, and the limits in Settings.
//
// The other Workbench check (harness-workbench.mjs) runs against mock mode,
// where local sessions are refused, so it can only show that pages render.
// This one starts its own backend in real mode and its own model server:
//
//   cd backend && uv sync            # once: the backend runs from its .venv
//   cd dashboard && npm run build    # the backend serves out/
//   npm i --no-save playwright && node e2e/workbench-session.mjs
//
// What it starts, and why nothing can be spent or touched outside a temporary
// folder, is in support/live-session.mjs. The model is a scripted server on a
// free loopback port. Docker is a script that only says whether it is
// running, so the run is the same with or without a real one
// (tests/test_harness_docker_real.py runs that).
//
// Set SHOTS=<folder> to keep screenshots, CHROME_BIN to choose the browser.
import fs from "node:fs";
import path from "node:path";
import { check, ok, squash, until } from "./support/live-session.mjs";
import { visit } from "./support/visit.mjs";

const MODEL = "scripted-coder";
const BUG = "return a - b";
const CHECK = "sh check.sh";

// -- the scripted model ------------------------------------------------------------

let finish;               // ends the reply to "Say it slowly"
let away = false;         // the model server answers "not now"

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
  "Say it slowly": [{ text: "This much is there already.", until: new Promise((r) => (finish = r)) }],
  "Are you there": ["Yes, here again."],
  "Look it up": [["mcp__notes__search", { text: "add" }], "The notes say it all."],
  // The first reply only writes its call as text. Nothing has run by the next
  // request, so the model sends the same text again.
  "Look again": ['read_file {"path": "calc.py"}', "calc.py holds one function, add()."],
};

function answer({ messages }) {
  if (away) return { status: 503, error: "The server is busy" };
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

// -- the run ----------------------------------------------------------------------------

// A `docker` whose daemon runs once the file `running` exists beside it.
const docker = '#!/bin/sh\n[ "$1" = info ] && [ -e "${0%/*}/running" ]\n';
const files = {
  "calc.py": `def add(a, b):\n    ${BUG}\n`,
  "check.sh": 'grep "a + b" calc.py && echo "check passed"\n',
};

await check({ files, models: [MODEL], answer, docker }, async (place) => {
  const { home, repo, bin, base, token, page, requests, call, shot } = place;

  // The page's live stream, to break it in part 5 as a sleeping computer does.
  // The first one is ended by the backend, after 3 seconds and not an hour.
  const streams = [];
  page.on("request", (r) => {
    if (r.url().includes("/events?stream=true")) streams.push(new URL(r.url()));
  });
  await page.addInitScript(() => {
    if (location.protocol === "about:") return;   // where visit() begins: nothing can be stored there
    const real = window.fetch;
    window.breakStream = () => {};
    let limit = sessionStorage.getItem("ended") ? "" : "&max_seconds=3";
    window.fetch = (url, options) => {
      if (!String(url).includes("/events?stream=true")) return real(url, options);
      const cut = new AbortController();
      window.breakStream = () => cut.abort();
      const asked = url + limit;
      limit = "";
      sessionStorage.setItem("ended", "yes");
      return real(asked, { ...options, signal: AbortSignal.any([options.signal, cut.signal]) });
    };
  });

  // 1. A folder nobody allowed: refused, and the form says how to allow it.
  await visit(page, `${base}/workbench/?token=${token}`, "/harness/sessions");
  await page.getByTestId("new-workbench-session-btn").click();
  const form = page.getByRole("dialog");
  await form.getByLabel("Model", { exact: true }).fill(`local:e2e/${MODEL}`);
  await form.getByLabel("Where it works").selectOption("local");
  await form.getByLabel("Folder on this computer", { exact: true }).fill(repo);
  await form.getByLabel("What should it do? (optional)").fill("Fix the bug in calc.py");

  // Where commands run: Docker is offered once it is there, and picking this
  // computer instead is what this session gets.
  const inDocker = form.getByRole("radio", { name: /In a Docker container/ });
  const onThisComputer = form.getByRole("radio", { name: /Directly on this computer/ });
  await form.getByText("Not available: docker info exited 1").waitFor();
  ok(await inDocker.isDisabled() && await onThisComputer.isChecked(),
     "without Docker, commands run on this computer");
  await shot("0-no-docker");
  fs.writeFileSync(path.join(bin, "running"), "");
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
  await form.getByRole("button", { name: "Start session" }).click();
  await form.getByText("Local workspaces are off: allow a folder in Settings").waitFor();
  ok((await call("GET", "/harness/sessions")).body.sessions.length === 0,
     "no session starts in a folder nobody allowed");
  await shot("1-not-allowed");

  // 2. Allow it on the spot and start.
  await form.getByRole("button", { name: "Allow this folder" }).click();
  await form.getByText("Agents may not work in this folder yet.").waitFor({ state: "detached" });
  await form.getByRole("button", { name: repo, exact: true }).waitFor();
  await shot("2-allowed");
  await form.getByRole("button", { name: "Start session" }).click();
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
  // Each thing the agent did is one line, in words (Phase 483).
  const lines = stream.getByTestId("tool-line");
  const said = async () => (await lines.allInnerTexts()).map(squash);
  ok(String(await said()) === `Read calc.py done Expand,Change calc.py done Expand,Run ${CHECK} not done yet`,
     "the page says in words what the agent did, and what still waits", String(await said()));
  await shot("3-asks");
  await approve.click();
  await page.getByText("Fixed add() in calc.py. The check passes.").first().waitFor();
  await until("the run to end", async () => (await view()).status === "completed");
  const check = (await results())[2];
  ok(check.content.includes("check passed"), "the approved command ran", check.content);
  ok((await said())[2] === `Run ${CHECK} done Expand` && (await said()).length === 3,
     "its line says that it is done", String(await said()));
  await lines.nth(1).getByRole("button").click();
  const opened = await lines.nth(1).innerText();
  ok(opened.includes(`-    ${BUG}`) && opened.includes('"old_text"') && opened.includes("Hide"),
     "a click shows what was changed, and what the model asked for", opened);
  await lines.nth(1).getByRole("button").click();
  ok(await page.getByTestId("session-stop").count() === 0,
     "a finished run shows no stop message");
  // Below the model's answer stands what its tool results show.
  const record = page.getByTestId("run-record");
  await record.waitFor();
  const done = squash(await record.innerText());
  ok(done.includes("Wrote calc.py. Ran 1 command, 0 failed."), "the page says what the run did", done);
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
  await record.waitFor();
  const undone = squash(await record.innerText());
  ok(undone.includes("Wrote no file. The last edit of calc.py failed."),
     "and what it did not do", undone);
  await until("the newest turn after sending a message", atTheEnd, 5000);

  // The live stream breaks. It broke for good, and with it all live text; an
  // hour was enough, because the backend ends each stream then (Phase 256).
  const cursor = (url) => Number(url.searchParams.get("after"));
  ok(streams[0].searchParams.has("max_seconds") &&
     await until("the next stream", () => streams.length > 1, 5000).catch(() => false) &&
     cursor(streams[1]) > 0, "a stream that the backend ends is opened again");
  const before = streams.length;
  await page.evaluate(() => window.breakStream());
  const back = await until("the stream", () => streams.length > before, 5000).catch(() => false);
  ok(back && cursor(streams.at(-1)) >= cursor(streams.at(-2)) && cursor(streams.at(-1)) > 0,
     "a broken live stream is opened again, where it stopped");
  await composer.fill("Say it slowly");
  await composer.press("Enter");
  ok(await until("live text", async () => squash(await stream.innerText())
       .includes("This much is there already."), 8000).catch(() => false) &&
     (await view()).status === "running", "text is shown while the model still writes it");
  finish();
  await until("the reply to end", async () => (await view()).status === "completed");
  await until("one copy of it", async () => squash(await stream.innerText())
    .split("This much is there already.").length === 2, 8000);
  ok(true, "and stands there once when it is done");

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

  // 6b. The model's server gives no answer for a moment. That was the end of the
  // run after half a minute (Phase 277), and nothing on the page said why it stood.
  away = true;
  await composer.fill("Are you there?");
  await composer.press("Enter");
  const noAnswer = stream.getByText("The model gives no answer, so it is asked again");
  await noAnswer.waitFor();
  ok(squash(await noAnswer.innerText()).includes("The server is busy") &&
     (await view()).status === "running", "the page says that the model gives no answer");
  await until("the newest line in view", atTheEnd, 5000);
  await shot("6b-no-answer");
  away = false;
  await page.getByText("Yes, here again.").first().waitFor();
  await noAnswer.waitFor({ state: "detached" });
  ok(true, "and goes on when it answers again");

  // 6c. A token limit, set on a session that is there already. Once one was
  // reached, only the API could raise it (Phase 451).
  const tokens = page.getByLabel("Token limit");
  const allowed = async () => (await view()).token_budget;
  await tokens.fill("many");
  await tokens.press("Enter");
  await page.getByText(/Not saved: "many" is not an amount/).waitFor();
  await tokens.fill("5");
  await tokens.press("Enter");
  await until("the limit", async () => (await allowed()) === 5);
  const askedBefore = requests.length;
  await composer.fill("Leave it, once more");
  await composer.press("Enter");
  await stop.waitFor();
  const used = squash(await stop.innerText());
  ok(used.includes("its token limit is used up") && used.includes("Raise the limit or empty it") &&
     requests.length === askedBefore, "a session past its token limit asks the model nothing", used);
  await shot("6c-token-limit");
  await tokens.fill("");
  await tokens.press("Enter");
  await until("no limit", async () => (await allowed()) === null);
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  await stop.waitFor({ state: "detached" });
  await until("the reply", async () => (await view()).status === "completed");
  ok(requests.length === askedBefore + 1, "without the limit, Resume goes on");

  // 7. Settings lists the folder; removing it closes the session's folder.
  await visit(page, `${base}/settings/?tab=agents`, "/harness/local-folders");
  const card = page.locator("#local-folders");
  await card.getByText(repo, { exact: true }).waitFor();
  await card.scrollIntoViewIfNeeded();
  await shot("7-settings");
  await card.getByRole("button", { name: `Stop allowing ${repo}` }).click();
  await card.getByText("No folder is allowed yet").waitFor();
  ok(true, "Settings lists the folder and removes it");
  await visit(page, `${base}/workbench/`, "/harness/sessions");
  await page.getByText(session.title).first().click();
  await composer.fill("Fix the bug again");
  await composer.press("Enter");
  await page.getByText(/cannot continue: Local workspaces are off/).first().waitFor();
  ok(true, "a session in a removed folder is refused, with the reason");
  await shot("7-removed-folder");

  // 8. And back, typed in Settings this time.
  await visit(page, `${base}/settings/?tab=agents`, "/harness/local-folders");
  await card.getByLabel("Folder to allow").fill(home);
  await card.getByRole("button", { name: "Allow folder" }).click();
  await card.getByText("can never be a workspace").waitFor();
  ok(true, "Settings shows why a folder is refused");
  await card.getByLabel("Folder to allow").fill(repo);
  await card.getByRole("button", { name: "Allow folder" }).click();
  await card.getByRole("button", { name: `Stop allowing ${repo}` }).waitFor();
  ok(true, "a folder typed in Settings is allowed");

  // 9. A session in Docker with an image of its own, remembered for the next.
  await visit(page, `${base}/workbench/`, "/harness/sessions");
  const newSession = page.getByTestId("new-workbench-session-btn");
  await newSession.click();
  ok(await until("the last choice", () => onThisComputer.isChecked()),
     "the form remembers this computer was picked");
  await inDocker.check();
  await image.fill("node:22 --privileged");
  await form.getByRole("button", { name: "Start session" }).click();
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
  await form.getByRole("button", { name: "Start session" }).click();
  await form.waitFor({ state: "detached" });
  await page.getByText(/commands run in a Docker container \(node:22\)/).waitFor();
  ok(true, "the session says which image its commands run in");
  await newSession.click();
  await image.waitFor();
  ok(await inDocker.isChecked() && (await image.inputValue()) === "node:22",
     "the form remembers the image");

  // 10. An external MCP server. Settings listed them, and nothing in the page
  // could give one to a session.
  const settings = (tab) => `${base}/settings/?tab=${tab}&token=${token}`;
  await visit(page, settings("agents"), "/harness/mcp-servers");
  const servers = page.locator("section", { hasText: "External MCP Servers" }).last();
  await servers.getByText('"command": "/path/to/server"').waitFor();
  ok(true, "without a server, Settings shows what an entry looks like");
  const python = path.resolve("../backend/.venv/bin/python");
  fs.writeFileSync(path.join(home, "notes.py"), [
    "from mcp.server.fastmcp import FastMCP",
    'server = FastMCP("notes")',
    "@server.tool()",
    "def search(text: str) -> str:",
    '    "Searches the notes."',
    '    return f"the notes on {text}"',
    "server.run()", ""].join("\n"));
  fs.writeFileSync(path.join(place.data, "mcp_servers.json"), JSON.stringify({ mcpServers: {
    notes: { command: python, args: [path.join(home, "notes.py")], auto_approve: ["search"] },
    keyless: { command: python, args: ["-c", "import sys; sys.exit('A_KEY is required')"] },
    broken: { command: python, autoApprove: [] } } }));
  await servers.getByRole("button", { name: "Connect & refresh" }).click();
  await servers.getByText("connected", { exact: true }).waitFor({ timeout: 30000 });
  const listed = squash(await servers.innerText());
  ok(/notes stdio tools: 1, about \d+ tokens in every request connected search/i.test(listed),
     "it says which tools a server has, and what they take", listed);
  ok(listed.includes("It said: A_KEY is required"), "and why another did not start", listed);
  await shot("10-mcp-settings");

  await visit(page, `${base}/workbench/?token=${token}`, "/harness/sessions");
  await page.getByTestId("new-workbench-session-btn").click();
  await form.getByLabel("Model", { exact: true }).fill(`local:e2e/${MODEL}`);
  await form.getByLabel("Where it works").selectOption("none");
  await form.getByLabel("What should it do? (optional)").fill("Look it up");
  await form.getByRole("checkbox", { name: /^notes/ }).check();
  ok(await form.getByRole("checkbox", { name: /^broken/ }).isDisabled() &&
     await form.getByText("asks before every tool except search").count() === 1,
     "the form offers the servers, and says which cannot be used");
  await shot("10-mcp-form");
  await form.getByRole("button", { name: "Start session" }).click();
  await form.waitFor({ state: "detached" });
  await page.getByText("The notes say it all.").first().waitFor();
  const [asked] = (await call("GET", "/harness/sessions")).body.sessions;
  const found = (await call("GET", `/harness/sessions/${asked.id}`)).body.turns
    .find((t) => t.role === "tool");
  ok(found.content.includes("the notes on add"), "the session used it", found.content);
  ok(await page.getByText("MCP: notes").count() === 1, "and says that it has it");

  // 11. Limits. With every key a new limit was saved, "12" was $1 in between,
  // and 0 was the default. A cap that is no number made a token without one.
  await visit(page, settings("limits"), "/preferences");
  const limit = page.getByLabel("Max hourly spend (USD)");
  const saved = async () =>
    (await call("GET", "/preferences")).body.preferences.guardrails.max_hourly_spend_usd;
  await limit.fill("12");
  await page.getByText("Not saved yet. Press Enter.").waitFor();
  await new Promise((r) => setTimeout(r, 400));
  ok(await saved() === 0, "a limit is not saved while it is typed");
  await limit.press("Enter");
  await until("the limit", async () => (await saved()) === 12);
  for (const [typed, says] of [["1,50", "is not an amount"], ["0", "0 does not stop launches"]]) {
    await limit.fill(typed);
    await limit.press("Enter");
    await page.getByText(says).waitFor();
  }
  ok(await saved() === 12, "what is no limit is said and not saved");

  const made = async () => (await call("GET", "/principals")).body.principals;
  await page.getByLabel("Name of the token").fill("helper");
  await page.getByLabel("Hourly cap in USD").fill("1,50");
  await page.getByRole("button", { name: "Make a token" }).click();
  await page.getByText("No token was made.").waitFor();
  ok((await made()).length === 0, "a cap that is none makes no token");
  await page.getByLabel("Hourly cap in USD").fill("1.50");
  await page.getByRole("button", { name: "Make a token" }).click();
  await page.getByText("Token for 'helper'").waitFor();
  const [helper] = await made();
  ok(helper.max_hourly_spend_usd === 1.5, "and one that is makes one with it", JSON.stringify(helper));
  await shot("11-token");
});
