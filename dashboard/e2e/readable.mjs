// Can everything on the pages be read, in words that somebody new knows, has every
// field a name, and is the spend chart as wide as its card?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/readable.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
import { chromium } from "playwright";
import { unreadable } from "./support/contrast.mjs";
import { places, somethingToShow } from "./support/places.mjs";
import { visit } from "./support/visit.mjs";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
await somethingToShow(BASE);

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.setDefaultTimeout(10000);
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
const readable = async (what) => {
  await page.waitForTimeout(700);
  const low = await unreadable(page.locator("body"));
  ok(low.length === 0, `${what}${low.length ? `:\n        ${low.join("\n        ")}` : ""}`);
  await plain(what);
};
const plain = async (what) => {
  // Our own names for things. The audit log keeps them: it shows what was recorded.
  // Also in the choices of a list and in the hints that a mouse brings up. A
  // model's address (instance:<id>) is one of those.
  const said = await page.evaluate(() => [
    document.body.innerText,
    ...[...document.querySelectorAll("option")].map((e) => e.textContent),
    ...["title", "placeholder", "aria-label"].flatMap((name) =>
      [...document.querySelectorAll(`[${name}]`)].map((e) => e.getAttribute(name))),
  ].join("\n"));
  const ours = what.endsWith("audit") ? [] : said
    .match(/[^\n]*\b(brains?|shootouts?|capsules?|cockpit|filebases?|swarm|principals?|harness|model hub|instances?(?!:)|loopback|fixture|buckets|serving plans?|waiting_approval)\b(?!\.md)[^\n]*/gi) ?? [];
  if (ours.length) ok(false, `${what} has words of ours:\n        ${ours.join("\n        ")}`);
  // A placeholder is gone with the first letter, and a screen reader may never say it.
  const nameless = await page.evaluate(() =>
    [...document.querySelectorAll("input, select, textarea")]
      .filter((e) => e.checkVisibility() && !e.labels?.length && !e.getAttribute("aria-label"))
      .map((e) => e.outerHTML.slice(0, 160)));
  if (nameless.length) ok(false, `${what} has fields without a name:\n        ${nameless.join("\n        ")}`);
};

for (const [name, path, asksFor, ...opened] of places(page)) {
  await visit(page, `${BASE}${path}`, asksFor);
  await readable(name);
  // The first page shows the machines at once and has no title.
  if (path !== "/") {
    const titles = await page.getByRole("heading", { level: 1 }).allInnerTexts();
    ok(titles.length === 1 && titles[0].includes(name.split(":")[0]),
       `${name}: the page says its name (${titles.join(", ")})`);
  }
  for (const [what, act] of opened) {
    await act();
    await readable(`${name}, ${what}`);
  }
  if (name === "Jobs") {
    const template = page.getByLabel("Template", { exact: true });
    const all = await template.locator("option").evaluateAll((them) => them.map((o) => o.value).filter(Boolean));
    for (const one of all) {
      await template.selectOption(one);
      await plain(`Jobs, ${one}`);
    }
    ok(all.length > 10, `the words of each job were read (${all.length})`);
  }
}

await visit(page, `${BASE}/history`, "/spend/breakdown");
const chart = page.getByRole("img", { name: "Spend over the chosen time" });
await chart.waitFor();
for (const width of [1400, 900]) {
  await page.setViewportSize({ width, height: 1000 });
  await page.waitForTimeout(300);
  const [drawn, card] = await chart.evaluate((svg) => {
    const bars = [...svg.querySelectorAll("rect")].map((r) => r.getBoundingClientRect().right);
    const box = svg.parentElement.getBoundingClientRect();
    return [Math.max(...bars) - box.left, box.width];
  });
  ok(drawn > card * 0.97 && drawn <= card + 1,
     `in a window of ${width} the chart fills its card (${Math.round(drawn)} of ${Math.round(card)})`);
}
await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} failed`);
  process.exit(1);
}
console.log("\nall passed");
