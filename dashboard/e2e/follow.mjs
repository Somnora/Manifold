// Does a conversation stay where the person scrolled to, and follow otherwise?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend); what is said is made up here:
//   BASE=http://127.0.0.1:8123 node e2e/follow.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own;
// SHOTS=<folder> keeps a screenshot.
//
// Both the Workbench and the chat with a served model keep the newest words in
// view. Whoever scrolled up in the Workbench could be sent back to the end at
// once, and in the chat with every word that arrived.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (test, ms = 10000) => {
  for (const end = Date.now() + ms; Date.now() < end; await sleep(50))
    if (await test()) return true;
  return false;
};
const left = (box) => box.evaluate(
  (el) => Math.round(el.scrollHeight - el.scrollTop - el.clientHeight));
const atEnd = async (box) => (await left(box)) < 2;
const wheel = async (page, box, by) => {
  await box.hover();
  await page.mouse.wheel(0, by);
  await sleep(700);
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const newPage = async () => {
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  page.setDefaultTimeout(15000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  return page;
};

// 1. The Workbench. The page asks for the session every three seconds.
{
  const page = await newPage();
  const turn = (step, lines) => ({
    step_index: step, role: step % 2 ? "assistant" : "user",
    content: Array(lines).fill(`Turn ${step}.`).join("\n\n"),
  });
  const session = {
    id: "a", title: "Alpha", status: "completed", model_ref: "local:test",
    workspace_kind: "none", workspace_root: null, parent_session_id: null,
    forked_from_step: null, sandbox: "none", tool_mode: "native", tool_names: [],
    running: false, pending_approvals: [], last_error: null, checkpoints: [],
    turns: [turn(0, 1), turn(1, 60)],
  };
  await page.route(/\/harness\/sessions(\/|$|\?)/, (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith("/sessions")) return route.fulfill({ json: { sessions: [session] } });
    if (path.endsWith("/events"))
      return route.fulfill({ contentType: "text/event-stream", body: ": ok\n\n" });
    if (path.endsWith("/swarm")) return route.fulfill({ json: { tree: null } });
    if (path.endsWith("/messages")) {
      // The answer can be there as soon as the message is.
      const next = session.turns.length;
      session.turns = [...session.turns, turn(next, 1), turn(next + 1, 30)];
      return route.fulfill({ json: {} });
    }
    return route.fulfill({ json: session });
  });
  await page.goto(`${BASE}/workbench?session=a`, { waitUntil: "domcontentloaded" });
  const stream = page.getByTestId("session-stream");
  const jump = page.getByRole("button", { name: /Jump to latest/ });
  await stream.waitFor();
  ok(await until(() => atEnd(stream)), "a session opens at its newest turn");
  await sleep(1000);
  await wheel(page, stream, -600);
  ok((await left(stream)) > 400 && (await jump.isVisible()),
     `scrolled up, it stays there (${await left(stream)} px above the end)`);

  session.turns = [...session.turns, turn(2, 1), turn(3, 5)];
  await page.getByText("Turn 3.").first().waitFor({ state: "attached" });
  await sleep(500);
  ok((await left(stream)) > 400, "also when a turn arrives");
  if (await jump.isVisible()) await jump.click();
  ok(await until(() => atEnd(stream), 1500) && !(await jump.isVisible()),
     "the button goes to the end");
  session.turns = [...session.turns, turn(4, 1), turn(5, 30)];
  await page.getByText("Turn 5.").first().waitFor({ state: "attached" });
  ok(await until(() => atEnd(stream), 1500), "and the next turn is followed");
  // The same turns, one of them longer than before.
  session.turns = [...session.turns.slice(0, -1), turn(5, 60)];
  ok(await until(async () => (await stream.innerText()).split("Turn 5.").length === 61)
     && await until(() => atEnd(stream), 1500), "so is a turn that grows");

  await wheel(page, stream, -600);
  await page.locator("textarea").fill("Go on");
  await page.locator("textarea").press("Enter");
  await page.getByText("Turn 6.").first().waitFor({ state: "attached" });
  ok(await until(() => atEnd(stream), 1500), "a message of one's own goes to the end");

  // A long session goes on from a summary, with the newest turns copied after it.
  session.turns = [turn(0, 1), turn(1, 1),
    { step_index: 2, role: "compaction", content: "What was found out." },
    ...[0, 1].map((n) => ({ ...turn(n, 1), step_index: n + 3,
                            meta: { copied_from_step: n } })), turn(5, 1)];
  await page.getByText(/Context compacted at step 2/).click();
  ok(await page.getByText("What was found out.").isVisible(),
     "the summary that a long session goes on from can be read");
  const said = await stream.innerText();
  ok(["Turn 0.", "Turn 1.", "Turn 5."].every((t) => said.split(t).length === 2),
     "and what it copied for the model is shown once");
  if (process.env.SHOTS)
    await stream.screenshot({ path: `${process.env.SHOTS}/compacted.png` });
  await page.close();
}

// 2. The chat. Its answer arrives word by word for as long as the check needs.
{
  const page = await newPage();
  await page.route("**/instances/i-1/model*", (route) => route.fulfill({
    json: { serving: true, ready: true, model_id: "test-model", port: 8000, endpoints: [],
            advice: "Going by its name, test-model needs reasoning_parser=qwen3." } }));
  await page.addInitScript(() => {
    sessionStorage.setItem("manifold-dock", JSON.stringify({
      sessions: [{ id: "c1", kind: "chat", title: "box", instanceId: "i-1" }],
      active: "c1", open: true }));
    const real = window.fetch;
    window.fetch = (url, init) => {
      if (!String(url).endsWith("/instances/i-1/chat")) return real(url, init);
      const text = new TextEncoder();
      return Promise.resolve(new Response(new ReadableStream({
        async start(out) {
          for (let i = 0; !window.enough; i++) {
            const delta = { content: `Line ${i}.\n` };
            out.enqueue(text.encode(`data: ${JSON.stringify({ choices: [{ delta }] })}\n\n`));
            await new Promise((r) => setTimeout(r, 30));
          }
          // Then the token limit ends it.
          out.enqueue(text.encode(`data: ${JSON.stringify({
            choices: [{ delta: {}, finish_reason: "length" }] })}\n\n`));
          out.close();
        },
      })));
    };
  });
  await page.goto(`${BASE}/`, { waitUntil: "domcontentloaded" });
  const field = page.getByPlaceholder(/message/i).first();
  await field.fill("Count");
  await field.press("Enter");
  const answer = page.getByText("Line 0.");
  await answer.waitFor();
  const box = answer.locator("xpath=ancestor::div[contains(@class, 'overflow-y-auto')][1]");
  ok(await until(async () => (await answer.innerText()).includes("Line 60."), 8000)
     && await until(() => atEnd(box), 1000), "the chat follows the answer");
  // The field was shut while the answer came, and somebody had to click into it again.
  await page.keyboard.type("And then?");
  await page.keyboard.press("Enter");
  ok(await field.inputValue() === "And then?",
     "the next question can be written meanwhile, and waits");
  ok(await page.getByText("test-model needs reasoning_parser=qwen3").isVisible(),
     "and says what the model's server lacks");
  // At the dock's usual size. The chat was higher than the dock, so the answer
  // was out of view above and the field cut off below.
  const seen = (locator, fromBottom) => locator.evaluate((el, fromBottom) => {
    const r = el.getBoundingClientRect();
    return el.contains(document.elementFromPoint(r.left + r.width / 2, r.bottom - fromBottom));
  }, fromBottom);
  ok(await seen(field, 2) && await seen(box, 14) && await seen(box, 80),
     "the newest lines and the whole field to write in are in view");
  await wheel(page, box, -300);
  const top = await box.evaluate((el) => el.scrollTop);
  await sleep(700);
  ok((await box.evaluate((el) => el.scrollTop)) === top && !(await atEnd(box)),
     "scrolled up, it stays there while more arrives");
  await wheel(page, box, 100000);
  await sleep(300);
  ok(await until(() => atEnd(box), 1000), "back at the end, it follows again");
  await page.evaluate(() => { window.enough = true; });
  const cut = page.getByText(/reached its token limit/);
  ok(await until(async () => (await cut.count()) === 1, 3000)
     && await until(() => atEnd(box), 1000), "an answer that was cut off says so");

  // Dragged high in a large window, its own buttons were outside of a smaller one.
  await page.evaluate(() => sessionStorage.setItem("manifold-dock", JSON.stringify({
    ...JSON.parse(sessionStorage.getItem("manifold-dock")), height: 900 })));
  await page.setViewportSize({ width: 900, height: 600 });
  await page.reload({ waitUntil: "domcontentloaded" });
  const hide = page.getByRole("button", { name: "Hide", exact: true });
  await hide.waitFor();
  ok((await hide.boundingBox()).y > 0, "a terminal is never higher than the window");
}

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall passed");
process.exit(fail.length ? 1 : 0);
