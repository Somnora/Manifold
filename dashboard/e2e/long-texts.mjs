// Does every page stay inside the window when names and texts are long?
//
// The demo has short ones. With two templates that somebody had written for
// themselves the Jobs page was 2,118 pixels wide in a window of 900, and its buttons
// were out of sight (Phase 525). Here every name and text that the backend sends is
// made long on its way to the page.
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/long-texts.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
import { chromium } from "playwright";
import { places, somethingToShow } from "./support/places.mjs";
import { visit } from "./support/visit.mjs";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};

// As long as a careless person or a program makes them, and a path has no place
// where a line could end.
const WORD = "_without_any_room_to_end_the_line".repeat(5);
const SENTENCE = " and it goes on, because nobody thought of a page".repeat(8) + ` /workspace/${WORD}`;
const TEXTS = new Set(["description", "error", "message", "detail", "purpose", "note", "summary",
  "status_detail", "lifecycle_detail", "waiting_reason", "last_error", "goal", "reason", "body", "content"]);
const NAMES = new Set(["name", "path", "filesystem", "command", "model", "model_id", "file", "actor",
  "owner", "root_path", "workdir"]);
const longer = (value, key, names) => {
  if (Array.isArray(value)) return value.map((one) => longer(one, key, names));
  if (value && typeof value === "object")
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, longer(v, k, names)]));
  if (typeof value !== "string" || !value) return value;
  if (TEXTS.has(key)) return value + SENTENCE;
  return names && NAMES.has(key) ? value + WORD : value;
};

await somethingToShow(BASE);
const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
for (const width of [900, 1280]) {
  const page = await browser.newPage({ viewport: { width, height: 800 } });
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  await page.route((url) => url.origin === BASE, async (route) => {
    const request = route.request();
    if (request.method() !== "GET" || request.resourceType() !== "fetch" || request.url().includes("/events"))
      return route.continue();
    try {
      const answer = await route.fetch();
      let json;
      try { json = await answer.json(); } catch { return await route.fulfill({ response: answer }); }
      // The jobs keep their names, by which the page knows them. One of somebody's
      // own comes along.
      const jobs = new URL(request.url()).pathname === "/templates";
      json = longer(json, "", !jobs);
      if (jobs) json.templates.push({ ...json.templates[0], name: `my-own${WORD}`, custom: true });
      return await route.fulfill({ response: answer, json });
    } catch { /* the page went on to another one */ }
  });
  const inside = async (what) => {
    await page.waitForTimeout(600);
    const [wide, over] = await page.evaluate(() => {
      const out = [...document.querySelectorAll("body *")].filter((e) => {
        const box = e.getBoundingClientRect();
        if (!box.width || box.right <= innerWidth + 1) return false;
        for (let p = e.parentElement; p && p !== document.body; p = p.parentElement)
          if (getComputedStyle(p).overflowX !== "visible") return false;
        return true;
      });
      const wide = document.documentElement.scrollWidth - innerWidth;
      // A word can stick out of a box that is itself inside the window.
      if (wide > 0 && !out.length) {
        const words = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        while (words.nextNode()) {
          range.selectNodeContents(words.currentNode);
          if (range.getBoundingClientRect().right > innerWidth + 1) out.push(words.currentNode.parentElement);
        }
      }
      return [wide,
        out.filter((e) => !out.some((other) => other !== e && e.contains(other)))
          .slice(0, 5).map((e) => e.outerHTML.slice(0, 260))];
    });
    ok(wide <= 0 && !over.length,
       `${what} stays inside a window of ${width}${wide > 0 ? `: ${wide} too wide` : ""}${over.map((e) => `\n        ${e}`).join("")}`);
  };
  for (const [name, path, asksFor, ...opened] of places(page)) {
    await visit(page, `${BASE}${path}`, asksFor);
    await inside(name);
    for (const [what, act] of opened) {
      try { await act(); } catch (e) {
        ok(false, `${name}, ${what} opens in a window of ${width}: ${e.message.slice(0, 600)}`);
        if (process.env.SHOTS) await page.screenshot({ path: `${process.env.SHOTS}/long-${width}-${name}.png` });
        break;
      }
      await inside(`${name}, ${what}`);
    }
  }
  await page.close();
}
await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} failed`);
  process.exit(1);
}
console.log("\nall passed");
